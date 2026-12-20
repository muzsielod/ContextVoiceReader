using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed record MmsPersonalLanguageResult(
    string Language,
    string Status,
    int TrainingSamples,
    int HeldOutSamples,
    int OptimizerSteps,
    double TrainingSeconds,
    string ModelDirectory,
    string ReportPath,
    string Error);

public sealed record MmsPersonalVoiceRunResult(
    string RunDirectory,
    string ReportPath,
    string Summary,
    IReadOnlyList<MmsPersonalLanguageResult> Languages,
    bool TrainingDataReady,
    bool HeldOutEvaluationPassed);

public sealed class MmsVitsPersonalVoiceService
{
    // The first personal-voice milestone is Hungarian-only; English remains available in the reader.
    private static readonly string[] TargetLanguages = { "hu" };

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase
    };

    private readonly string _localAppData =
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

    private bool _isRunning;
    private CancellationTokenSource? _runCancellation;

    public void RequestStop() => _runCancellation?.Cancel();

    public string TrainingRuntimeRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "ModelRuntime", "MMS-VITS-Training");

    public string TrainingPythonExecutable =>
        Path.Combine(TrainingRuntimeRoot, "venv", "Scripts", "python.exe");

    public string TrainingCheckpointsDirectory =>
        Path.Combine(TrainingRuntimeRoot, "checkpoints");

    public string TrainerDirectory =>
        Path.Combine(AppContext.BaseDirectory, "tools", "mms_vits_training");

    public string OutputRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "VoiceData", "Generated", "MMS-VITS", "PersonalVoice");

    public string LastRunDirectory { get; private set; } = "";

    public bool IsRunning => _isRunning;

    public bool IsPrepared =>
        File.Exists(TrainingPythonExecutable) &&
        File.Exists(Path.Combine(TrainingRuntimeRoot, "mms-vits-training-install.json"));

    public async Task<MmsPersonalVoiceRunResult> CreateModelsAutomaticallyAsync(
        DatasetManifestService manifest,
        MmsVitsService mmsVits,
        OfflineSpeechRecognitionService whisper,
        Action<string>? reportLine = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        ArgumentNullException.ThrowIfNull(mmsVits);
        ArgumentNullException.ThrowIfNull(whisper);

        if (_isRunning)
            throw new InvalidOperationException("An automatic MMS-VITS voice run is already in progress.");

        _isRunning = true;
        using var activeCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        _runCancellation = activeCancellation;
        cancellationToken = activeCancellation.Token;

        var runId = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff");
        var runDirectory = Path.Combine(OutputRoot, "Run-" + runId);
        LastRunDirectory = runDirectory;

        var languageResults = new List<MmsPersonalLanguageResult>();
        var reportPath = Path.Combine(runDirectory, "automatic-run-report.json");
        var runLogPath = Path.Combine(runDirectory, "run.log");
        var originalReportLine = reportLine;
        var logSync = new object();
        void PersistLogLine(string message)
        {
            originalReportLine?.Invoke(message);
            lock (logSync)
                File.AppendAllText(runLogPath, $"[{DateTime.UtcNow:O}] {message}{Environment.NewLine}", new UTF8Encoding(false));
        }
        reportLine = PersistLogLine;
        var trainingDataReady = false;
        var heldOutEvaluationPassed = false;
        var auditReportPath = Path.Combine(runDirectory, "dataset-audit.json");
        var trainingDatasetDirectory = Path.Combine(runDirectory, "training-data");
        var validationReportPath = Path.Combine(runDirectory, "held-out-evaluation.json");
        var stage = "Starting local MMS-VITS personal-voice pipeline";

        try
        {
            Directory.CreateDirectory(runDirectory);
            cancellationToken.ThrowIfCancellationRequested();
            reportLine?.Invoke("Starting fully automated local Hungarian personal-voice model creation.");
            reportLine?.Invoke("Original WAVs and the existing manifest will remain unchanged.");

            if (!mmsVits.IsPrepared)
            {
                stage = "Preparing public MMS-VITS generator models";
                reportLine?.Invoke("Preparing the two public MMS-VITS base models...");
                await mmsVits.PrepareAsync(reportLine);
            }
            else
            {
                reportLine?.Invoke("The public English and Hungarian MMS-VITS generator checkpoints are already prepared.");
            }

            cancellationToken.ThrowIfCancellationRequested();
            if (!whisper.IsPrepared)
            {
                stage = "Preparing local Whisper speech-recognition runtime";
                reportLine?.Invoke("Preparing offline Whisper locally to check every Hungarian recording against its prompt...");
                await whisper.PrepareAsync(reportLine);
            }
            else
            {
                reportLine?.Invoke("Offline Whisper large-v3-turbo is already available locally.");
            }

            stage = "Auditing local recordings";
            var auditInputPath = Path.Combine(runDirectory, "dataset-audit-input.json");
            await BuildAuditInputAsync(manifest, auditInputPath, reportLine, cancellationToken);

            var auditScript = Path.Combine(TrainerDirectory, "Audit-MmsVitsDataset.py");
            EnsureFile(auditScript, "The automatic MMS-VITS dataset audit script is missing.");
            var auditStart = CreatePythonStartInfo(whisper.PythonExecutable, whisper.RuntimeRoot, offline: true);
            AddArguments(auditStart,
                auditScript,
                "--model-directory", whisper.ModelDirectory,
                "--input-manifest", auditInputPath,
                "--output-json", auditReportPath,
                "--cpu-threads", "8",
                "--minimum-candidates-per-language", "10",
                "--languages", "hu");

            reportLine?.Invoke("Checking the local Hungarian recordings with offline Whisper: prompt agreement, language identity, audio level, clipping, silence and duration.");
            var auditExitCode = await RunProcessAsync(
                auditStart, reportLine, "Automatic dataset quality screening failed.",
                timeout: TimeSpan.FromMinutes(45), cancellationToken: cancellationToken, allowedExitCodes: [0, 3]);

            if (!File.Exists(auditReportPath))
                throw new InvalidOperationException("The local dataset audit ended without producing its JSON report.");

            using var auditDocument = JsonDocument.Parse(await File.ReadAllTextAsync(auditReportPath, cancellationToken));
            var auditRoot = auditDocument.RootElement;
            trainingDataReady = auditRoot.TryGetProperty("trainingReady", out var readyElement) &&
                                readyElement.ValueKind == JsonValueKind.True;
            var auditCounts = ReadLanguageCandidateCounts(auditRoot);

            if (!trainingDataReady || auditExitCode != 0)
            {
                var message =
                    "Automatic quality screening did not approve enough Hungarian recordings. " +
                    "No training was started and no original files were changed. " +
                    $"Hungarian: {auditCounts["hu"].Included}/{auditCounts["hu"].Total} candidates. " +
                    "The audit report lists each excluded recording and the reason.";
                reportLine?.Invoke(message);
                var summary = message + Environment.NewLine + "Audit report: " + auditReportPath;
                await WriteRunReportAsync(
                    reportPath, runId, stage, trainingDataReady, heldOutEvaluationPassed,
                    auditReportPath, trainingDatasetDirectory, validationReportPath,
                    languageResults, summary, cancellationToken);
                return new MmsPersonalVoiceRunResult(
                    runDirectory, reportPath, summary, languageResults, false, false);
            }

            reportLine?.Invoke(
                $"Automatic screening passed for Hungarian: {auditCounts["hu"].Included}/{auditCounts["hu"].Total} candidates. Preparing private training copies.");

            stage = "Preparing isolated CPU training runtime";
            if (!IsPrepared)
            {
                var setupScript = Path.Combine(AppContext.BaseDirectory, "tools", "Setup-MmsVitsTraining.ps1");
                EnsureFile(setupScript, "The isolated MMS-VITS training runtime setup script is missing.");
                var setup = CreatePowerShellStartInfo(setupScript);
                AddArguments(setup, "-InstallRoot", TrainingRuntimeRoot,
                    "-InferenceRuntimeRoot", mmsVits.RuntimeRoot);
                setup.WorkingDirectory = AppContext.BaseDirectory;
                setup.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
                setup.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
                setup.Environment["WANDB_DISABLED"] = "true";
                setup.Environment["DO_NOT_TRACK"] = "1";
                reportLine?.Invoke("Installing a separate CPU-only PyTorch training environment. The working inference environment will not be changed.");
                await RunProcessAsync(setup, reportLine, "MMS-VITS training runtime setup failed.",
                    timeout: TimeSpan.FromMinutes(45), cancellationToken: cancellationToken);
            }
            else
            {
                reportLine?.Invoke("The isolated MMS-VITS CPU training runtime is already installed.");
            }

            stage = "Preparing discriminator checkpoints";
            var checkpointScript = Path.Combine(TrainerDirectory, "Prepare-MmsVitsTrainingCheckpoints.py");
            EnsureFile(checkpointScript, "The public MMS-VITS discriminator checkpoint preparation script is missing.");
            var checkpointStart = CreatePythonStartInfo(TrainingPythonExecutable, TrainingRuntimeRoot, offline: false);
            AddArguments(checkpointStart,
                checkpointScript,
                "--models-directory", mmsVits.ModelsDirectory,
                "--training-checkpoints-directory", TrainingCheckpointsDirectory,
                "--trainer-directory", TrainerDirectory,
                "--languages", "hu");
            checkpointStart.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
            checkpointStart.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
            checkpointStart.Environment["WANDB_DISABLED"] = "true";
            reportLine?.Invoke("Downloading the public MMS discriminator checkpoints and combining them with the already-downloaded generators. Only public model files are downloaded.");
            await RunProcessAsync(checkpointStart, reportLine,
                "MMS-VITS generator/discriminator checkpoint preparation failed.",
                timeout: TimeSpan.FromMinutes(45), cancellationToken);

            stage = "Preparing private training audio";
            var prepareDataScript = Path.Combine(TrainerDirectory, "Prepare-MmsVitsTrainingData.py");
            EnsureFile(prepareDataScript, "The local MMS-VITS training-data preparation script is missing.");
            var dataStart = CreatePythonStartInfo(TrainingPythonExecutable, TrainingRuntimeRoot, offline: true);
            AddArguments(dataStart,
                prepareDataScript,
                "--audit-json", auditReportPath,
                "--output-directory", trainingDatasetDirectory,
                "--seed", "555",
                "--languages", "hu");
            reportLine?.Invoke("Creating deterministic 16 kHz mono training and held-out copies. The original 44.1 kHz recordings are read-only.");
            await RunProcessAsync(dataStart, reportLine,
                "MMS-VITS private training-data preparation failed.",
                timeout: TimeSpan.FromMinutes(20), cancellationToken: cancellationToken);

            stage = "Fine-tuning the Hungarian personal-voice model";
            foreach (var language in TargetLanguages)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var languageReportPath = Path.Combine(runDirectory, $"personal-voice-{language}-report.json");
                try
                {
                    reportLine?.Invoke(
                        $"Starting the bounded {language.ToUpperInvariant()} CPU fine-tuning run. " +
                        "The safety budget is 10 minutes per language; training stops if losses become non-finite.");

                    var trainingScript = Path.Combine(TrainerDirectory, "Train-MmsVitsPersonalVoice.py");
                    EnsureFile(trainingScript, "The bounded MMS-VITS personal voice trainer is missing.");
                    var trainingStart = CreatePythonStartInfo(TrainingPythonExecutable, TrainingRuntimeRoot, offline: true);
                    AddArguments(trainingStart,
                        trainingScript,
                        "--language", language,
                        "--training-python", TrainingPythonExecutable,
                        "--trainer-directory", TrainerDirectory,
                        "--training-checkpoints-directory", TrainingCheckpointsDirectory,
                        "--training-dataset-directory", trainingDatasetDirectory,
                        "--output-directory", runDirectory,
                        "--max-training-seconds", "600",
                        "--hard-timeout-seconds", "720",
                        "--max-steps", "1000",
                        "--cpu-threads", "8");

                    await RunProcessAsync(trainingStart, reportLine,
                        $"{language.ToUpperInvariant()} MMS-VITS training or export failed.",
                        timeout: TimeSpan.FromMinutes(15), cancellationToken: cancellationToken);

                    if (!File.Exists(languageReportPath))
                        throw new InvalidOperationException(
                            $"{language.ToUpperInvariant()} training finished without producing its personal-voice report.");

                    using var languageDocument = JsonDocument.Parse(
                        await File.ReadAllTextAsync(languageReportPath, cancellationToken));
                    var languageRoot = languageDocument.RootElement;
                    var status = GetJsonString(languageRoot, "status", "unknown");
                    var modelDirectory = GetJsonString(languageRoot, "exportDirectory", "");
                    var steps = GetJsonInt(languageRoot, "optimizerSteps");
                    var seconds = GetJsonDouble(languageRoot, "trainingSeconds");
                    var trainCount = GetJsonInt(languageRoot, "trainingSampleCount");
                    var testCount = GetJsonInt(languageRoot, "heldOutSampleCount");

                    if (status != "trained-and-exported" ||
                        !File.Exists(Path.Combine(modelDirectory, "model.safetensors")))
                        throw new InvalidOperationException(
                            $"{language.ToUpperInvariant()} training report exists but the exported inference model did not pass file validation.");

                    languageResults.Add(new MmsPersonalLanguageResult(
                        language, status, trainCount, testCount, steps, seconds,
                        modelDirectory, languageReportPath, ""));
                    reportLine?.Invoke(
                        $"{language.ToUpperInvariant()} model exported after {steps} optimizer steps. " +
                        $"Training time: {seconds:F1}s. Model: {modelDirectory}");
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    languageResults.Add(new MmsPersonalLanguageResult(
                        language, "failed-or-not-exported", 0, 0, 0, 0,
                        "", languageReportPath, ex.Message));
                    reportLine?.Invoke($"{language.ToUpperInvariant()} training did not produce an export: {ex.Message}");
                }
            }

            stage = "Evaluating held-out generated speech";
            var successful = languageResults
                .Where(x => x.Status == "trained-and-exported")
                .ToDictionary(x => x.Language, StringComparer.OrdinalIgnoreCase);

            if (successful.Count > 0)
            {
                var evaluationLanguages = successful.Keys.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToArray();
                var evalItems = await BuildHeldOutEvaluationInputAsync(
                    trainingDatasetDirectory, runDirectory, evaluationLanguages, cancellationToken);
                var evalInputPath = Path.Combine(runDirectory, "held-out-evaluation-input.json");
                await File.WriteAllTextAsync(
                    evalInputPath,
                    JsonSerializer.Serialize(new { items = evalItems }, JsonOptions),
                    new UTF8Encoding(false),
                    cancellationToken);

                var evalStart = CreatePythonStartInfo(whisper.PythonExecutable, whisper.RuntimeRoot, offline: true);
                var evaluationArguments = new List<string>
                {
                    auditScript,
                    "--model-directory", whisper.ModelDirectory,
                    "--input-manifest", evalInputPath,
                    "--output-json", validationReportPath,
                    "--cpu-threads", "8",
                    "--minimum-candidates-per-language", "1",
                    "--languages"
                };
                evaluationArguments.AddRange(evaluationLanguages);
                AddArguments(evalStart, evaluationArguments.ToArray());

                reportLine?.Invoke("Running local Whisper on the held-out Hungarian samples generated by the exported model.");
                var evalExit = await RunProcessAsync(
                    evalStart, reportLine,
                    "Held-out speech evaluation process failed.",
                    timeout: TimeSpan.FromMinutes(15), cancellationToken: cancellationToken, allowedExitCodes: [0, 3]);

                if (File.Exists(validationReportPath))
                {
                    using var evalDocument = JsonDocument.Parse(await File.ReadAllTextAsync(validationReportPath, cancellationToken));
                    heldOutEvaluationPassed =
                        evalDocument.RootElement.TryGetProperty("trainingReady", out var evalReady) &&
                        evalReady.ValueKind == JsonValueKind.True && evalExit == 0;
                }
            }
            else
            {
                reportLine?.Invoke("Held-out comparison was not run because no Hungarian model export was available.");
            }

            stage = "Complete";
            var successfulCount = languageResults.Count(x => x.Status == "trained-and-exported");
            var summaryText = BuildFinalSummary(
                languageResults, trainingDataReady, heldOutEvaluationPassed,
                auditReportPath, validationReportPath, runDirectory);

            await WriteRunReportAsync(
                reportPath, runId, stage, trainingDataReady, heldOutEvaluationPassed,
                auditReportPath, trainingDatasetDirectory, validationReportPath,
                languageResults, summaryText, cancellationToken);

            reportLine?.Invoke(summaryText);
            if (successfulCount == 0)
                reportLine?.Invoke("No personal-voice model was exported. The generic base models and original voice recordings remain intact.");

            return new MmsPersonalVoiceRunResult(
                runDirectory, reportPath, summaryText, languageResults,
                trainingDataReady, heldOutEvaluationPassed);
        }
        catch (OperationCanceledException)
        {
            var summary = "The automatic MMS-VITS run was cancelled. Original recordings and public base-model checkpoints were not changed.";
            try
            {
                await WriteRunReportAsync(
                    reportPath, runId, stage + " (cancelled)", trainingDataReady,
                    heldOutEvaluationPassed, auditReportPath, trainingDatasetDirectory,
                    validationReportPath, languageResults, summary, CancellationToken.None);
            }
            catch { }
            throw;
        }
        catch (Exception ex)
        {
            var summary = $"Automatic MMS-VITS pipeline stopped during: {stage}. {ex.GetType().Name}: {ex.Message}";
            var setupLogPath = Path.Combine(TrainingRuntimeRoot, "setup.log");
            if (stage == "Preparing isolated CPU training runtime" && File.Exists(setupLogPath))
            {
                summary += Environment.NewLine + "Detailed setup log: " + setupLogPath;
                try
                {
                    var diagnosticLines = File.ReadAllLines(setupLogPath)
                        .Where(line => !string.IsNullOrWhiteSpace(line))
                        .TakeLast(12);
                    var diagnosticTail = string.Join(Environment.NewLine, diagnosticLines);
                    if (!string.IsNullOrWhiteSpace(diagnosticTail))
                        summary += Environment.NewLine + "Last setup details:" + Environment.NewLine + diagnosticTail;
                }
                catch (IOException)
                {
                    // The run folder and setup-log path remain available for manual inspection.
                }
            }
            reportLine?.Invoke(summary);
            try
            {
                await WriteRunReportAsync(
                    reportPath, runId, stage, trainingDataReady,
                    heldOutEvaluationPassed, auditReportPath, trainingDatasetDirectory,
                    validationReportPath, languageResults, summary, CancellationToken.None);
            }
            catch { }
            throw new InvalidOperationException(summary + Environment.NewLine + "Local run folder: " + runDirectory, ex);
        }
        finally
        {
            _runCancellation = null;
            _isRunning = false;
        }
    }

    private async Task<string> BuildAuditInputAsync(
        DatasetManifestService manifest,
        string outputPath,
        Action<string>? reportLine,
        CancellationToken cancellationToken)
    {
        var items = new List<object>();
        var usedIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var language in TargetLanguages)
        {
            var prompts = PromptLibrary.Load(language)
                .GroupBy(item => item.Id, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.First(),
                    StringComparer.OrdinalIgnoreCase);
            var entries = await manifest.LoadRecordingsAsync(language);

            if (entries.Count == 0)
                throw new InvalidOperationException($"No {language.ToUpperInvariant()} recordings are present in the local manifest.");

            foreach (var entry in entries)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (string.IsNullOrWhiteSpace(entry.PromptId) ||
                    !usedIds.Add(language + ":" + entry.PromptId))
                    throw new InvalidOperationException(
                        $"The local manifest contains a duplicate or empty {language.ToUpperInvariant()} prompt ID: '{entry.PromptId}'.");

                if (!prompts.TryGetValue(entry.PromptId, out var prompt) ||
                    string.IsNullOrWhiteSpace(prompt.Text))
                    throw new InvalidOperationException(
                        $"The expected {language.ToUpperInvariant()} prompt text for '{entry.PromptId}' is missing.");

                var fullPath = ResolveSafeVoicePath(manifest.RootDirectory, entry.RelativePath);
                if (!File.Exists(fullPath))
                    throw new FileNotFoundException($"The original WAV for '{entry.PromptId}' is missing.", fullPath);

                reportLine?.Invoke($"Inspecting local {language.ToUpperInvariant()} recording {entry.PromptId}...");
                var analysis = await WaveFileAnalyzer.AnalyzeAsync(fullPath);

                items.Add(new
                {
                    promptId = entry.PromptId,
                    language,
                    expectedText = prompt.Text,
                    audioPath = fullPath,
                    durationSeconds = analysis.Duration.TotalSeconds,
                    sampleRate = analysis.SampleRate,
                    channels = analysis.Channels,
                    rmsDbfs = analysis.RmsDbfs,
                    peakDbfs = analysis.PeakDbfs,
                    clippedSamplePercent = analysis.ClippedSamplePercent,
                    estimatedSilencePercent = analysis.EstimatedSilencePercent
                });
            }
        }

        var payload = new { items };
        await File.WriteAllTextAsync(
            outputPath,
            JsonSerializer.Serialize(payload, JsonOptions),
            new UTF8Encoding(false),
            cancellationToken);
        reportLine?.Invoke($"Local audit manifest prepared for {items.Count} source recordings.");
        return outputPath;
    }

    private async Task<List<object>> BuildHeldOutEvaluationInputAsync(
        string trainingDatasetDirectory,
        string runDirectory,
        IReadOnlyCollection<string> languages,
        CancellationToken cancellationToken)
    {
        var items = new List<object>();

        foreach (var language in languages)
        {
            var reportPath = Path.Combine(runDirectory, $"personal-voice-{language}-report.json");
            using var languageDocument = JsonDocument.Parse(await File.ReadAllTextAsync(reportPath, cancellationToken));
            if (!languageDocument.RootElement.TryGetProperty("samples", out var samples) ||
                samples.ValueKind != JsonValueKind.Array)
                throw new InvalidOperationException($"The {language.ToUpperInvariant()} exported-model report has no validation samples.");

            foreach (var sample in samples.EnumerateArray())
            {
                var promptId = GetJsonString(sample, "promptId", "");
                var text = GetJsonString(sample, "text", "");
                var audioPath = GetJsonString(sample, "outputPath", "");
                if (string.IsNullOrWhiteSpace(text) || string.IsNullOrWhiteSpace(audioPath))
                    continue;

                var analysis = await WaveFileAnalyzer.AnalyzeAsync(audioPath);
                items.Add(new
                {
                    promptId,
                    language,
                    expectedText = text,
                    audioPath,
                    durationSeconds = analysis.Duration.TotalSeconds,
                    sampleRate = analysis.SampleRate,
                    channels = analysis.Channels,
                    rmsDbfs = analysis.RmsDbfs,
                    peakDbfs = analysis.PeakDbfs,
                    clippedSamplePercent = analysis.ClippedSamplePercent,
                    estimatedSilencePercent = analysis.EstimatedSilencePercent
                });
            }
        }

        return items;
    }

    private static string ResolveSafeVoicePath(string rootDirectory, string relativePath)
    {
        if (string.IsNullOrWhiteSpace(relativePath) || Path.IsPathRooted(relativePath))
            throw new InvalidOperationException("The voice manifest contains an empty or rooted recording path.");

        var root = Path.GetFullPath(rootDirectory)
            .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
            + Path.DirectorySeparatorChar;
        var fullPath = Path.GetFullPath(Path.Combine(rootDirectory, relativePath));
        if (!fullPath.StartsWith(root, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("A voice manifest path escapes the local VoiceData root.");

        var current = root.TrimEnd(Path.DirectorySeparatorChar);
        var relative = Path.GetRelativePath(current, fullPath);
        var components = relative.Split(
            [Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar],
            StringSplitOptions.RemoveEmptyEntries);
        foreach (var component in components)
        {
            current = Path.Combine(current, component);
            if (!File.Exists(current) && !Directory.Exists(current))
                continue;
            var attributes = File.GetAttributes(current);
            if ((attributes & FileAttributes.ReparsePoint) != 0)
                throw new InvalidOperationException(
                    $"The local recording path contains a symbolic link or junction and was skipped: {current}");
        }

        return fullPath;
    }

    private static Dictionary<string, (int Included, int Total)> ReadLanguageCandidateCounts(JsonElement root)
    {
        var result = new Dictionary<string, (int Included, int Total)>(StringComparer.OrdinalIgnoreCase);
        if (!root.TryGetProperty("languages", out var languages) ||
            languages.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException("The local dataset audit did not return per-language results.");

        foreach (var language in TargetLanguages)
        {
            if (!languages.TryGetProperty(language, out var item))
                throw new InvalidOperationException($"The local dataset audit did not return {language.ToUpperInvariant()} results.");
            result[language] = (
                GetJsonInt(item, "included"),
                GetJsonInt(item, "total"));
        }
        return result;
    }

    private static string BuildFinalSummary(
        IReadOnlyList<MmsPersonalLanguageResult> results,
        bool dataReady,
        bool heldOutEvaluationPassed,
        string auditPath,
        string validationPath,
        string runDirectory)
    {
        var lines = new List<string>
        {
            "Automatic MMS-VITS personal-voice run finished.",
            ""
        };

        foreach (var result in results.OrderBy(item => item.Language, StringComparer.OrdinalIgnoreCase))
        {
            var language = result.Language.ToUpperInvariant();
            if (result.Status == "trained-and-exported")
            {
                lines.Add(
                    $"{language}: model exported; {result.OptimizerSteps} optimizer steps, " +
                    $"{result.TrainingSeconds:F1}s training, {result.TrainingSamples} train / {result.HeldOutSamples} held-out recordings.");
                lines.Add("  Model: " + result.ModelDirectory);
            }
            else
            {
                lines.Add($"{language}: no usable model was exported. {result.Error}");
            }
        }

        lines.Add("");
        lines.Add(dataReady
            ? "Automatic source-audio and transcript quality gate: passed."
            : "Automatic source-audio and transcript quality gate: not passed.");
        lines.Add(heldOutEvaluationPassed
            ? "Held-out speech check: passed Whisper language and transcript thresholds."
            : "Held-out speech check: not passed or not completed. Treat any exported model as experimental.");
        lines.Add("The exported models are non-commercial CC BY-NC 4.0 derivatives.");
        lines.Add("Audit: " + auditPath);
        if (File.Exists(validationPath))
            lines.Add("Held-out evaluation: " + validationPath);
        lines.Add("Complete local run: " + runDirectory);
        lines.Add("Original 44.1 kHz WAVs were read-only; training copies were resampled to 16 kHz mono and received one shared peak-safe gain.");
        lines.Add("No personal recordings, transcripts or trained weights were uploaded.");
        return string.Join(Environment.NewLine, lines);
    }

    private static async Task WriteRunReportAsync(
        string reportPath,
        string runId,
        string stage,
        bool trainingDataReady,
        bool heldOutEvaluationPassed,
        string auditReportPath,
        string trainingDatasetDirectory,
        string validationReportPath,
        IReadOnlyList<MmsPersonalLanguageResult> languageResults,
        string summary,
        CancellationToken cancellationToken)
    {
        var report = new
        {
            runId,
            createdUtc = DateTime.UtcNow,
            stage,
            modelFamily = "Meta MMS VITS",
            device = "CPU",
            trainingDataReady,
            heldOutEvaluationPassed,
            languages = languageResults,
            datasetAuditReport = auditReportPath,
            trainingDatasetDirectory,
            heldOutEvaluationReport = validationReportPath,
            summary,
            license = "CC-BY-NC-4.0",
            privacy = "All personal audio, transcripts, derived datasets and fine-tuned model weights remain on this PC. No personal data was uploaded."
        };
        await File.WriteAllTextAsync(
            reportPath,
            JsonSerializer.Serialize(report, JsonOptions),
            new UTF8Encoding(false),
            cancellationToken);
    }

    private static ProcessStartInfo CreatePowerShellStartInfo(string scriptPath)
    {
        var start = CreateProcessStartInfo("powershell.exe");
        start.ArgumentList.Add("-NoProfile");
        start.ArgumentList.Add("-ExecutionPolicy");
        start.ArgumentList.Add("Bypass");
        start.ArgumentList.Add("-File");
        start.ArgumentList.Add(scriptPath);
        return start;
    }

    private static ProcessStartInfo CreatePythonStartInfo(
        string pythonExecutable,
        string workingDirectory,
        bool offline)
    {
        var start = CreateProcessStartInfo(pythonExecutable);
        start.WorkingDirectory = workingDirectory;
        start.Environment["HF_HUB_OFFLINE"] = offline ? "1" : "0";
        start.Environment["TRANSFORMERS_OFFLINE"] = offline ? "1" : "0";
        start.Environment["HF_DATASETS_OFFLINE"] = offline ? "1" : "0";
        start.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
        start.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
        start.Environment["WANDB_DISABLED"] = "true";
        start.Environment["DO_NOT_TRACK"] = "1";
        start.Environment["TOKENIZERS_PARALLELISM"] = "false";
        start.Environment["CUDA_VISIBLE_DEVICES"] = "";
        start.Environment["OMP_NUM_THREADS"] = "8";
        start.Environment["OMP_WAIT_POLICY"] = "PASSIVE";
        return start;
    }

    private static ProcessStartInfo CreateProcessStartInfo(string executable) =>
        new()
        {
            FileName = executable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };

    private static void AddArguments(ProcessStartInfo startInfo, params string[] arguments)
    {
        foreach (var argument in arguments)
            startInfo.ArgumentList.Add(argument);
    }

    private static void EnsureFile(string path, string error)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException(error, path);
    }

    private static async Task<int> RunProcessAsync(
        ProcessStartInfo startInfo,
        Action<string>? reportLine,
        string failureMessage,
        TimeSpan? timeout,
        CancellationToken cancellationToken,
        int[]? allowedExitCodes = null)
    {
        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
            throw new InvalidOperationException($"Could not start process: {startInfo.FileName}");

        var stdoutTask = PumpOutputAsync(process.StandardOutput, reportLine);
        var stderrTask = PumpOutputAsync(process.StandardError, reportLine);
        try
        {
            if (timeout is null)
            {
                await process.WaitForExitAsync(cancellationToken);
            }
            else
            {
                using var timeoutSource = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                timeoutSource.CancelAfter(timeout.Value);
                try
                {
                    await process.WaitForExitAsync(timeoutSource.Token);
                }
                catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    try { process.Kill(entireProcessTree: true); }
                    catch { }
                    await process.WaitForExitAsync(CancellationToken.None);
                    await Task.WhenAll(stdoutTask, stderrTask);
                    throw new TimeoutException(
                        $"{failureMessage} The local process exceeded the safety timeout of {timeout.Value.TotalMinutes:F0} minutes.");
                }
            }

            await Task.WhenAll(stdoutTask, stderrTask);
            var exitCode = process.ExitCode;
            if (allowedExitCodes is not null && !allowedExitCodes.Contains(exitCode))
                throw new InvalidOperationException($"{failureMessage} Exit code: {exitCode}.");
            if (allowedExitCodes is null && exitCode != 0)
                throw new InvalidOperationException($"{failureMessage} Exit code: {exitCode}. Review the local log above.");
            return exitCode;
        }
        catch (OperationCanceledException)
        {
            try { process.Kill(entireProcessTree: true); }
            catch { }
            await Task.WhenAll(stdoutTask, stderrTask);
            throw;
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

    private static string GetJsonString(JsonElement element, string propertyName, string fallback)
    {
        return element.TryGetProperty(propertyName, out var value) &&
               value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? fallback
            : fallback;
    }

    private static int GetJsonInt(JsonElement element, string propertyName)
    {
        return element.TryGetProperty(propertyName, out var value) && value.TryGetInt32(out var result)
            ? result
            : 0;
    }

    private static double GetJsonDouble(JsonElement element, string propertyName)
    {
        return element.TryGetProperty(propertyName, out var value) && value.TryGetDouble(out var result)
            ? result
            : 0;
    }
}
