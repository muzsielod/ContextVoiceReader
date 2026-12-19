using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed record VoiceTrainingDatasetResult(
    string DirectoryPath,
    int TotalCount,
    int EnglishCount,
    int HungarianCount,
    int TrainingCount,
    int ValidationCount,
    int UnreviewedCount);

public sealed class MossVoiceTrainingService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true
    };

    private readonly string _localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    private string _activeStopFile = "";
    private bool _busy;

    public string RuntimeRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "ModelRuntime", "MOSS-VoiceTraining");

    public string TrainingRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "VoiceData", "Training");

    public string ModelDirectory => Path.Combine(
        RuntimeRoot, "models", "MOSS-TTS-Local-Transformer-v1.5");

    public string CodecDirectory => Path.Combine(
        RuntimeRoot, "models", "MOSS-Audio-Tokenizer-v2");

    public string PythonExecutable => Path.Combine(RuntimeRoot, "venv", "Scripts", "python.exe");

    public string RunDirectory => Path.Combine(TrainingRoot, "Runs", "PersonalVoice-LoRA");

    public string ActiveDatasetMarkerPath => Path.Combine(TrainingRoot, "active-dataset.json");

    public bool IsBusy => _busy;

    public bool HasCleanupTargets =>
        Directory.Exists(RuntimeRoot) ||
        Directory.Exists(Path.Combine(TrainingRoot, "Datasets", "Dataset-Current")) ||
        Directory.Exists(RunDirectory) ||
        File.Exists(ActiveDatasetMarkerPath);

    public bool CanRequestStop => _busy && !string.IsNullOrWhiteSpace(_activeStopFile);

    public bool IsRuntimePrepared =>
        File.Exists(PythonExecutable) &&
        File.Exists(Path.Combine(RuntimeRoot, "moss-v15-training-runtime.json")) &&
        File.Exists(Path.Combine(ModelDirectory, "model.safetensors")) &&
        File.Exists(Path.Combine(ModelDirectory, "config.json")) &&
        File.Exists(Path.Combine(CodecDirectory, "model.safetensors.index.json")) &&
        File.Exists(Path.Combine(CodecDirectory, "config.json"));

    public string? ActiveDatasetDirectory
    {
        get
        {
            try
            {
                if (!File.Exists(ActiveDatasetMarkerPath)) return null;
                using var document = JsonDocument.Parse(File.ReadAllText(ActiveDatasetMarkerPath));
                var value = document.RootElement.GetProperty("directory").GetString();
                if (string.IsNullOrWhiteSpace(value)) return null;

                var fullPath = Path.GetFullPath(value);
                var trainingRoot = Path.GetFullPath(TrainingRoot)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
                    + Path.DirectorySeparatorChar;
                if (!fullPath.StartsWith(trainingRoot, StringComparison.OrdinalIgnoreCase))
                    return null;
                return fullPath;
            }
            catch
            {
                return null;
            }
        }
    }

    public bool IsDatasetPrepared
    {
        get
        {
            var directory = ActiveDatasetDirectory;
            return directory is not null &&
                   File.Exists(Path.Combine(directory, "dataset.json")) &&
                   File.Exists(Path.Combine(directory, "train.jsonl")) &&
                   File.Exists(Path.Combine(directory, "validation.jsonl"));
        }
    }

    public string GetStatusText()
    {
        if (!IsRuntimePrepared)
            return "The separate MOSS v1.5 CPU training runtime is not prepared.";
        if (!IsDatasetPrepared)
            return "Training runtime ready. Prepare a local text/audio-code dataset before training.";
        return "Training runtime and prepared bilingual dataset are ready. Training runs locally and can be resumed.";
    }

    public async Task PrepareRuntimeAsync(Action<string>? reportLine = null)
    {
        if (_busy) throw new InvalidOperationException("Another voice-training operation is already running.");

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Setup-MossV15Training.ps1");
        if (!File.Exists(script))
            throw new FileNotFoundException("The MOSS v1.5 training setup script was not found.", script);

        Directory.CreateDirectory(RuntimeRoot);
        Directory.CreateDirectory(TrainingRoot);

        _busy = true;
        try
        {
            var startInfo = CreateProcessStartInfo("powershell.exe");
            startInfo.WorkingDirectory = AppContext.BaseDirectory;
            startInfo.ArgumentList.Add("-NoProfile");
            startInfo.ArgumentList.Add("-ExecutionPolicy");
            startInfo.ArgumentList.Add("Bypass");
            startInfo.ArgumentList.Add("-File");
            startInfo.ArgumentList.Add(script);
            startInfo.ArgumentList.Add("-InstallRoot");
            startInfo.ArgumentList.Add(RuntimeRoot);
            await RunProcessAsync(startInfo, reportLine, "MOSS v1.5 training environment setup failed.");

            if (!IsRuntimePrepared)
                throw new InvalidOperationException(
                    "The setup script ended, but the pinned training model, codec or private Python runtime is missing.");
        }
        finally
        {
            _busy = false;
        }
    }

    public async Task RunPreflightAsync(Action<string>? reportLine = null)
    {
        EnsureRuntimePrepared();
        if (_busy) throw new InvalidOperationException("Another voice-training operation is already running.");

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Probe-MossV15Training.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("The MOSS training preflight script was not found.", script);

        _busy = true;
        try
        {
            var startInfo = CreateProcessStartInfo(PythonExecutable);
            startInfo.WorkingDirectory = RuntimeRoot;
            startInfo.ArgumentList.Add(script);
            startInfo.ArgumentList.Add("--install-root");
            startInfo.ArgumentList.Add(RuntimeRoot);
            startInfo.Environment["HF_HUB_OFFLINE"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
            await RunProcessAsync(startInfo, reportLine, "The local CPU training preflight did not pass.");
        }
        finally
        {
            _busy = false;
        }
    }

    public async Task<VoiceTrainingDatasetResult> PrepareDatasetAsync(
        DatasetManifestService manifest,
        Action<string>? reportLine = null)
    {
        EnsureRuntimePrepared();
        if (_busy) throw new InvalidOperationException("Another voice-training operation is already running.");

        Directory.CreateDirectory(TrainingRoot);
        var datasetDirectory = Path.Combine(TrainingRoot, "Datasets", "Dataset-Current");
        Directory.CreateDirectory(datasetDirectory);
        var rawManifestPath = Path.Combine(datasetDirectory, "raw-manifest.jsonl");

        var samples = new List<Dictionary<string, object?>>();
        var englishCount = 0;
        var hungarianCount = 0;
        var unreviewedCount = 0;

        await AddLanguageAsync("en", "English");
        await AddLanguageAsync("hu", "Hungarian");

        if (englishCount == 0 || hungarianCount == 0)
            throw new InvalidOperationException(
                $"A bilingual training dataset needs recordings in both languages. Found English={englishCount}, Hungarian={hungarianCount}.");

        var manifestText = new StringBuilder();
        foreach (var sample in samples)
            manifestText.AppendLine(JsonSerializer.Serialize(sample));
        await File.WriteAllTextAsync(rawManifestPath, manifestText.ToString(), new UTF8Encoding(false));

        // Invalidate the previous active marker until this dataset has been fully
        // encoded and split. The stable current directory lets a rerun resume the
        // previous partial audio-code file rather than restarting all WAVs.
        if (File.Exists(ActiveDatasetMarkerPath))
            File.Delete(ActiveDatasetMarkerPath);

        reportLine?.Invoke(
            $"Creating local audio-code dataset from {samples.Count} indexed recordings " +
            $"({englishCount} English, {hungarianCount} Hungarian).");
        if (unreviewedCount > 0)
            reportLine?.Invoke(
                $"Notice: {unreviewedCount} recording(s) are not marked approved in the manifest. " +
                "Review transcripts and audio before treating this pilot checkpoint as a finished voice.");

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Prepare-MossV15TrainingData.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("The MOSS v1.5 training-data preparation script was not found.", script);

        _busy = true;
        try
        {
            var startInfo = CreateProcessStartInfo(PythonExecutable);
            startInfo.WorkingDirectory = RuntimeRoot;
            startInfo.ArgumentList.Add(script);
            startInfo.ArgumentList.Add("--model-directory");
            startInfo.ArgumentList.Add(ModelDirectory);
            startInfo.ArgumentList.Add("--codec-directory");
            startInfo.ArgumentList.Add(CodecDirectory);
            startInfo.ArgumentList.Add("--input-jsonl");
            startInfo.ArgumentList.Add(rawManifestPath);
            startInfo.ArgumentList.Add("--output-directory");
            startInfo.ArgumentList.Add(datasetDirectory);
            startInfo.ArgumentList.Add("--cpu-threads");
            startInfo.ArgumentList.Add("4");
            startInfo.ArgumentList.Add("--validation-fraction");
            startInfo.ArgumentList.Add("0.2");
            startInfo.ArgumentList.Add("--seed");
            startInfo.ArgumentList.Add("42");
            startInfo.ArgumentList.Add("--resume");
            startInfo.Environment["HF_HUB_OFFLINE"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
            startInfo.Environment["TOKENIZERS_PARALLELISM"] = "false";

            await RunProcessAsync(startInfo, reportLine, "MOSS audio-code preparation failed.");

            var datasetMetadataPath = Path.Combine(datasetDirectory, "dataset.json");
            var trainPath = Path.Combine(datasetDirectory, "train.jsonl");
            var validationPath = Path.Combine(datasetDirectory, "validation.jsonl");
            if (!File.Exists(datasetMetadataPath) || !File.Exists(trainPath) || !File.Exists(validationPath))
                throw new InvalidOperationException("Audio-code preparation completed without both train and validation files.");

            using var metadata = JsonDocument.Parse(await File.ReadAllTextAsync(datasetMetadataPath));
            var root = metadata.RootElement;
            var result = new VoiceTrainingDatasetResult(
                datasetDirectory,
                root.GetProperty("total_samples").GetInt32(),
                root.GetProperty("english_count").GetInt32(),
                root.GetProperty("hungarian_count").GetInt32(),
                root.GetProperty("train_count").GetInt32(),
                root.GetProperty("validation_count").GetInt32(),
                unreviewedCount);

            var marker = new
            {
                directory = datasetDirectory,
                preparedUtc = DateTime.UtcNow.ToString("O"),
                datasetIdentity = root.GetProperty("dataset_identity").GetString(),
                totalCount = result.TotalCount,
                trainCount = result.TrainingCount,
                validationCount = result.ValidationCount
            };
            await File.WriteAllTextAsync(
                ActiveDatasetMarkerPath,
                JsonSerializer.Serialize(marker, JsonOptions),
                new UTF8Encoding(false));

            reportLine?.Invoke(
                $"Prepared dataset: {result.TotalCount} total; {result.TrainingCount} training / " +
                $"{result.ValidationCount} validation.");
            reportLine?.Invoke("Original WAV files were read only. They were not moved, modified or uploaded.");
            return result;
        }
        finally
        {
            _busy = false;
        }

        async Task AddLanguageAsync(string languageCode, string languageName)
        {
            var prompts = PromptLibrary.Load(languageCode)
                .ToDictionary(item => item.Id, StringComparer.OrdinalIgnoreCase);
            var entries = await manifest.LoadRecordingsAsync(languageCode);
            foreach (var entry in entries)
            {
                if (!prompts.TryGetValue(entry.PromptId, out var prompt))
                    throw new InvalidOperationException(
                        $"The {languageName} prompt '{entry.PromptId}' is not present in the current prompt library.");

                var fullPath = Path.GetFullPath(Path.Combine(manifest.RootDirectory, entry.RelativePath));
                var rootPath = Path.GetFullPath(manifest.RootDirectory)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
                    + Path.DirectorySeparatorChar;
                if (!fullPath.StartsWith(rootPath, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException($"Recording path escapes the local voice-data directory: {entry.RelativePath}");
                if (!File.Exists(fullPath))
                    throw new FileNotFoundException($"Indexed training recording is missing: {fullPath}");

                var fileInfo = new FileInfo(fullPath);
                samples.Add(new Dictionary<string, object?>
                {
                    ["id"] = entry.Id,
                    ["prompt_id"] = entry.PromptId,
                    ["language"] = languageName,
                    ["text"] = prompt.Text,
                    ["audio"] = fullPath,
                    ["review_status"] = entry.ReviewStatus,
                    ["duration_seconds"] = entry.DurationSeconds,
                    ["sample_rate"] = entry.SampleRate,
                    ["file_size"] = fileInfo.Length,
                    ["last_write_utc"] = fileInfo.LastWriteTimeUtc.ToString("O")
                });
                if (languageCode == "en") englishCount++; else hungarianCount++;
                if (!string.Equals(entry.ReviewStatus, "approved", StringComparison.OrdinalIgnoreCase))
                    unreviewedCount++;
            }
        }
    }

    public async Task RunTrainingAsync(
        int maximumSteps,
        Action<string>? reportLine = null)
    {
        EnsureRuntimePrepared();
        var datasetDirectory = ActiveDatasetDirectory;
        if (datasetDirectory is null || !IsDatasetPrepared)
            throw new InvalidOperationException("Prepare the local bilingual training dataset first.");
        if (maximumSteps < 1 || maximumSteps > 100000)
            throw new ArgumentOutOfRangeException(nameof(maximumSteps), "Maximum steps must be between 1 and 100000.");
        if (_busy) throw new InvalidOperationException("Another voice-training operation is already running.");

        Directory.CreateDirectory(RunDirectory);
        var stopFile = Path.Combine(RunDirectory, "STOP.REQUEST");
        if (File.Exists(stopFile)) File.Delete(stopFile);
        _activeStopFile = stopFile;

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Train-MossV15-LoRA.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("The MOSS v1.5 LoRA training script was not found.", script);

        _busy = true;
        try
        {
            var startInfo = CreateProcessStartInfo(PythonExecutable);
            startInfo.WorkingDirectory = RuntimeRoot;
            startInfo.ArgumentList.Add(script);
            startInfo.ArgumentList.Add("--model-directory");
            startInfo.ArgumentList.Add(ModelDirectory);
            startInfo.ArgumentList.Add("--train-jsonl");
            startInfo.ArgumentList.Add(Path.Combine(datasetDirectory, "train.jsonl"));
            startInfo.ArgumentList.Add("--validation-jsonl");
            startInfo.ArgumentList.Add(Path.Combine(datasetDirectory, "validation.jsonl"));
            startInfo.ArgumentList.Add("--output-directory");
            startInfo.ArgumentList.Add(RunDirectory);
            startInfo.ArgumentList.Add("--stop-file");
            startInfo.ArgumentList.Add(stopFile);
            startInfo.ArgumentList.Add("--max-steps");
            startInfo.ArgumentList.Add(maximumSteps.ToString(System.Globalization.CultureInfo.InvariantCulture));
            startInfo.ArgumentList.Add("--cpu-threads");
            startInfo.ArgumentList.Add("8");
            startInfo.ArgumentList.Add("--rank");
            startInfo.ArgumentList.Add("4");
            startInfo.ArgumentList.Add("--alpha");
            startInfo.ArgumentList.Add("8");
            startInfo.ArgumentList.Add("--learning-rate");
            startInfo.ArgumentList.Add("0.00001");
            startInfo.ArgumentList.Add("--save-every-steps");
            startInfo.ArgumentList.Add("1");
            startInfo.ArgumentList.Add("--resume");
            startInfo.Environment["HF_HUB_OFFLINE"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
            startInfo.Environment["TOKENIZERS_PARALLELISM"] = "false";

            reportLine?.Invoke(
                $"Starting/resuming CPU LoRA training to {maximumSteps} total steps. " +
                "The run checkpoints adapter and optimizer state locally.");
            await RunProcessAsync(startInfo, reportLine, "MOSS v1.5 LoRA training failed.");
            if (File.Exists(stopFile))
                File.Delete(stopFile);
        }
        finally
        {
            _busy = false;
            _activeStopFile = "";
        }
    }

    public void RequestStop(Action<string>? reportLine = null)
    {
        if (!_busy || string.IsNullOrWhiteSpace(_activeStopFile))
            return;

        Directory.CreateDirectory(Path.GetDirectoryName(_activeStopFile)!);
        File.WriteAllText(_activeStopFile, DateTime.UtcNow.ToString("O"), new UTF8Encoding(false));
        reportLine?.Invoke("Stop requested. Training will finish the current step and save a resumable checkpoint.");
    }

    public void OpenTrainingFolder()
    {
        Directory.CreateDirectory(TrainingRoot);
        Process.Start(new ProcessStartInfo("explorer.exe", TrainingRoot) { UseShellExecute = true });
    }

    public async Task<string> PreviewCleanupAsync(Action<string>? reportLine = null)
    {
        if (_busy)
            throw new InvalidOperationException("Another voice-training operation is already running.");
        if (!HasCleanupTargets)
            return "[MOSS cleanup] No MOSS-only training files were found.";

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Cleanup-MossV15Training.ps1");
        if (!File.Exists(script))
            throw new FileNotFoundException("The targeted MOSS training cleanup script was not found.", script);

        _busy = true;
        var preview = new StringBuilder();
        try
        {
            var startInfo = CreateProcessStartInfo("powershell.exe");
            startInfo.WorkingDirectory = AppContext.BaseDirectory;
            startInfo.ArgumentList.Add("-NoProfile");
            startInfo.ArgumentList.Add("-ExecutionPolicy");
            startInfo.ArgumentList.Add("Bypass");
            startInfo.ArgumentList.Add("-File");
            startInfo.ArgumentList.Add(script);

            void CaptureLine(string line)
            {
                preview.AppendLine(line);
                reportLine?.Invoke(line);
            }

            await RunProcessAsync(
                startInfo,
                CaptureLine,
                "The MOSS training cleanup preview failed.");

            return preview.ToString();
        }
        finally
        {
            _busy = false;
        }
    }

    public async Task CleanupTrainingArtifactsAsync(Action<string>? reportLine = null)
    {
        if (_busy)
            throw new InvalidOperationException("Stop the active voice-training operation before cleanup.");
        if (!HasCleanupTargets)
        {
            reportLine?.Invoke("No MOSS-only training files were found. Nothing needs to be removed.");
            return;
        }

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Cleanup-MossV15Training.ps1");
        if (!File.Exists(script))
            throw new FileNotFoundException("The targeted MOSS training cleanup script was not found.", script);

        _busy = true;
        try
        {
            var startInfo = CreateProcessStartInfo("powershell.exe");
            startInfo.WorkingDirectory = AppContext.BaseDirectory;
            startInfo.ArgumentList.Add("-NoProfile");
            startInfo.ArgumentList.Add("-ExecutionPolicy");
            startInfo.ArgumentList.Add("Bypass");
            startInfo.ArgumentList.Add("-File");
            startInfo.ArgumentList.Add(script);
            startInfo.ArgumentList.Add("-Apply");

            await RunProcessAsync(
                startInfo,
                reportLine,
                "The MOSS training cleanup did not complete.");

            if (HasCleanupTargets)
                throw new InvalidOperationException(
                    "Cleanup returned successfully, but one or more MOSS training targets still exist.");
        }
        finally
        {
            _busy = false;
        }
    }

    private void EnsureRuntimePrepared()
    {
        if (!IsRuntimePrepared)
            throw new InvalidOperationException(
                "Prepare the separate MOSS v1.5 training runtime and pinned public model assets first.");
    }

    private static ProcessStartInfo CreateProcessStartInfo(string executable) =>
        new()
        {
            FileName = executable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };

    private async Task RunProcessAsync(
        ProcessStartInfo startInfo,
        Action<string>? reportLine,
        string failureMessage)
    {
        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
            throw new InvalidOperationException($"Could not start process: {startInfo.FileName}");

        var stdoutTask = PumpOutputAsync(process.StandardOutput, reportLine);
        var stderrTask = PumpOutputAsync(process.StandardError, reportLine);
        try
        {
            await process.WaitForExitAsync();
            await Task.WhenAll(stdoutTask, stderrTask);
            if (process.ExitCode != 0)
                throw new InvalidOperationException($"{failureMessage} Exit code: {process.ExitCode}. Review the training log for details.");
        }
        finally
        {
        }
    }

    private static async Task PumpOutputAsync(StreamReader reader, Action<string>? reportLine)
    {
        while (await reader.ReadLineAsync() is { } line)
        {
            if (!string.IsNullOrWhiteSpace(line))
                reportLine?.Invoke(line);
        }
    }
}
