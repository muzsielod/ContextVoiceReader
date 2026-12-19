using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed record MmsLanguageDatasetReadiness(
    string Language,
    int RecordingCount,
    int UniquePromptCount,
    int ApprovedCount,
    int NeedsReviewCount,
    int RejectedCount,
    int InvalidCount,
    int DuplicatePromptCount,
    double TotalDurationSeconds,
    IReadOnlyList<int> SampleRates,
    IReadOnlyList<string> Issues);

public sealed record MmsDatasetReadiness(
    DateTime CreatedUtc,
    IReadOnlyList<MmsLanguageDatasetReadiness> Languages,
    string ReportPath)
{
    public string ToSummary()
    {
        var lines = new List<string>
        {
            "Local MMS-VITS dataset readiness check completed.",
            ""
        };

        foreach (var language in Languages)
        {
            lines.Add(
                $"{language.Language}: {language.RecordingCount} valid WAV(s), " +
                $"{language.UniquePromptCount} unique prompt(s), " +
                $"{TimeSpan.FromSeconds(language.TotalDurationSeconds):mm\\:ss} total audio, " +
                $"{language.ApprovedCount} approved / {language.NeedsReviewCount} needing review / {language.RejectedCount} rejected.");
            if (language.SampleRates.Count > 0)
                lines.Add($"  Sample rates: {string.Join(", ", language.SampleRates)} Hz.");
            if (language.InvalidCount > 0 || language.DuplicatePromptCount > 0)
                lines.Add($"  Data issues: {language.InvalidCount} invalid file(s), {language.DuplicatePromptCount} duplicate prompt ID(s).");
            foreach (var issue in language.Issues.Take(8))
                lines.Add("  • " + issue);
        }

        lines.Add("");
        lines.Add("The public fine-tuning guide describes good results with roughly 80–150 samples. " +
                  "Your English and Hungarian models are trained separately, so the current 22/25-recording pilot is below that example range for each language.");
        lines.Add("This check reads local WAVs only. It does not modify recordings, upload data or start training.");
        lines.Add("");
        lines.Add("Report: " + ReportPath);
        return string.Join(Environment.NewLine, lines);
    }
}

public sealed class MmsVitsService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase
    };

    private readonly string _localAppData =
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

    public string RuntimeRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "ModelRuntime", "MMS-VITS");

    public string ModelsDirectory => Path.Combine(RuntimeRoot, "models");
    public string PythonExecutable => Path.Combine(RuntimeRoot, "venv", "Scripts", "python.exe");
    public string OutputRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "VoiceData", "Generated", "MMS-VITS");

    public string LastResultsDirectory { get; private set; } = "";

    public bool IsPrepared =>
        File.Exists(PythonExecutable) &&
        File.Exists(Path.Combine(RuntimeRoot, "mms-vits-install.json")) &&
        File.Exists(Path.Combine(ModelsDirectory, "mms-vits-models.json")) &&
        IsModelPresent("eng") &&
        IsModelPresent("hun");

    public string GetStatusText() => IsPrepared
        ? "Both public MMS-VITS language checkpoints and the isolated CPU inference runtime are installed."
        : "MMS-VITS is not prepared. The first setup installs an isolated CPU runtime and downloads two public generator checkpoints.";

    public async Task PrepareAsync(Action<string>? reportLine = null)
    {
        var setupScript = Path.Combine(AppContext.BaseDirectory, "tools", "Setup-MmsVits.ps1");
        if (!File.Exists(setupScript))
            throw new FileNotFoundException("The MMS-VITS setup script was not found beside the application.", setupScript);

        Directory.CreateDirectory(RuntimeRoot);
        var startInfo = CreateProcessStartInfo("powershell.exe");
        startInfo.WorkingDirectory = AppContext.BaseDirectory;
        startInfo.ArgumentList.Add("-NoProfile");
        startInfo.ArgumentList.Add("-ExecutionPolicy");
        startInfo.ArgumentList.Add("Bypass");
        startInfo.ArgumentList.Add("-File");
        startInfo.ArgumentList.Add(setupScript);
        startInfo.ArgumentList.Add("-InstallRoot");
        startInfo.ArgumentList.Add(RuntimeRoot);
        startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
        startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";

        await RunProcessAsync(startInfo, reportLine, "MMS-VITS setup failed.");
        if (!IsPrepared)
            throw new InvalidOperationException(
                "Setup completed, but the verified Python runtime or one of the local model checkpoints is missing.");
    }

    public async Task<string> RunBaselineBenchmarkAsync(Action<string>? reportLine = null)
    {
        if (!IsPrepared)
            throw new InvalidOperationException("Prepare the MMS-VITS runtime and both language checkpoints first.");

        var runDirectory = Path.Combine(OutputRoot, "Benchmark-" + DateTime.UtcNow.ToString("yyyyMMdd-HHmmss"));
        Directory.CreateDirectory(runDirectory);

        var request = new
        {
            languages = new Dictionary<string, object[]>
            {
                ["en"] =
                [
                    new
                    {
                        id = "en-base-01",
                        text = "The old clock stopped just before midnight. Somewhere beyond the window, a door opened."
                    },
                    new
                    {
                        id = "en-base-02",
                        text = "She placed the small notebook beside the window and waited for the rain to stop."
                    }
                ],
                ["hu"] =
                [
                    new
                    {
                        id = "hu-base-01",
                        text = "A régi óra éjfél előtt néhány perccel megállt. Odakint, az ablakon túl, lassan kinyílt egy ajtó."
                    },
                    new
                    {
                        id = "hu-base-02",
                        text = "A kis füzetet az ablak mellé tette, és megvárta, amíg eláll az eső."
                    }
                ]
            }
        };

        var requestPath = Path.Combine(runDirectory, "benchmark-input.json");
        await File.WriteAllTextAsync(
            requestPath,
            JsonSerializer.Serialize(request, JsonOptions),
            new UTF8Encoding(false));

        var script = Path.Combine(AppContext.BaseDirectory, "tools", "Benchmark-MmsVits.py");
        if (!File.Exists(script))
            throw new FileNotFoundException("The MMS-VITS benchmark script was not found beside the application.", script);

        var startInfo = CreateProcessStartInfo(PythonExecutable);
        startInfo.WorkingDirectory = RuntimeRoot;
        startInfo.ArgumentList.Add(script);
        startInfo.ArgumentList.Add("--models-directory");
        startInfo.ArgumentList.Add(ModelsDirectory);
        startInfo.ArgumentList.Add("--requests-json");
        startInfo.ArgumentList.Add(requestPath);
        startInfo.ArgumentList.Add("--output-directory");
        startInfo.ArgumentList.Add(runDirectory);
        startInfo.ArgumentList.Add("--cpu-threads");
        startInfo.ArgumentList.Add("8");
        startInfo.Environment["HF_HUB_OFFLINE"] = "1";
        startInfo.Environment["TRANSFORMERS_OFFLINE"] = "1";
        startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
        startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
        startInfo.Environment["TOKENIZERS_PARALLELISM"] = "false";

        reportLine?.Invoke("Loading the English model on CPU. The first load includes disk/cache warm-up...");
        await RunProcessAsync(startInfo, reportLine, "MMS-VITS CPU benchmark failed.");

        var reportPath = Path.Combine(runDirectory, "benchmark-report.json");
        if (!File.Exists(reportPath))
            throw new InvalidOperationException("The benchmark process ended without producing benchmark-report.json.");

        using var report = JsonDocument.Parse(await File.ReadAllTextAsync(reportPath));
        var root = report.RootElement;
        var elapsed = root.TryGetProperty("totalElapsedSeconds", out var elapsedElement)
            ? elapsedElement.GetDouble()
            : 0;
        var lines = new List<string>
        {
            $"Base-model CPU benchmark completed in {elapsed:F1} seconds."
        };

        if (root.TryGetProperty("languages", out var languages) && languages.ValueKind == JsonValueKind.Array)
        {
            foreach (var language in languages.EnumerateArray())
            {
                var code = language.GetProperty("language").GetString() ?? "?";
                var meanRtf = language.GetProperty("meanRealTimeFactor").GetDouble();
                var loadSeconds = language.GetProperty("loadSeconds").GetDouble();
                lines.Add($"{code.ToUpperInvariant()}: load {loadSeconds:F1}s; mean RTF {meanRtf:F3}.");
            }
        }

        lines.Add("RTF below 1.0 means faster than real time. This is base-model synthesis, not personal-voice similarity or training speed.");
        lines.Add("Generated WAVs and report: " + runDirectory);
        reportLine?.Invoke(string.Join(Environment.NewLine, lines));

        LastResultsDirectory = runDirectory;
        return string.Join(Environment.NewLine, lines);
    }

    public async Task<MmsDatasetReadiness> AnalyzeDatasetReadinessAsync(
        DatasetManifestService manifest,
        Action<string>? reportLine = null)
    {
        ArgumentNullException.ThrowIfNull(manifest);

        var results = new List<MmsLanguageDatasetReadiness>();
        foreach (var language in new[] { ("en", "English"), ("hu", "Hungarian") })
        {
            reportLine?.Invoke($"Checking the local {language.Item2} WAV files and manifest entries...");
            var entries = await manifest.LoadRecordingsAsync(language.Item1);
            var issues = new List<string>();
            var seenPrompts = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var sampleRates = new SortedSet<int>();
            var validCount = 0;
            var approvedCount = 0;
            var needsReviewCount = 0;
            var rejectedCount = 0;
            var invalidCount = 0;
            var duplicates = 0;
            double totalDuration = 0;

            var root = Path.GetFullPath(manifest.RootDirectory)
                .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
                + Path.DirectorySeparatorChar;

            foreach (var entry in entries)
            {
                if (string.IsNullOrWhiteSpace(entry.PromptId) ||
                    !seenPrompts.Add(entry.PromptId))
                {
                    duplicates++;
                    issues.Add($"Duplicate or empty prompt ID: '{entry.PromptId}'.");
                    continue;
                }

                if (string.IsNullOrWhiteSpace(entry.RelativePath) || Path.IsPathRooted(entry.RelativePath))
                {
                    invalidCount++;
                    issues.Add($"{entry.PromptId}: manifest path is empty or rooted.");
                    continue;
                }

                string fullPath;
                try
                {
                    fullPath = Path.GetFullPath(Path.Combine(manifest.RootDirectory, entry.RelativePath));
                }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
                {
                    invalidCount++;
                    issues.Add($"{entry.PromptId}: invalid manifest path ({ex.Message}).");
                    continue;
                }

                if (!fullPath.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                {
                    invalidCount++;
                    issues.Add($"{entry.PromptId}: path escapes the local VoiceData directory.");
                    continue;
                }

                if (!File.Exists(fullPath))
                {
                    invalidCount++;
                    issues.Add($"{entry.PromptId}: WAV file is missing.");
                    continue;
                }

                try
                {
                    var analysis = await WaveFileAnalyzer.AnalyzeAsync(fullPath);
                    if (analysis.Duration.TotalSeconds <= 0 ||
                        analysis.SampleRate <= 0 ||
                        analysis.Channels < 1)
                    {
                        invalidCount++;
                        issues.Add($"{entry.PromptId}: WAV metadata is invalid.");
                        continue;
                    }

                    validCount++;
                    totalDuration += analysis.Duration.TotalSeconds;
                    sampleRates.Add(analysis.SampleRate);
                    if (string.Equals(entry.ReviewStatus, "approved", StringComparison.OrdinalIgnoreCase))
                        approvedCount++;
                    else if (string.Equals(entry.ReviewStatus, "rejected", StringComparison.OrdinalIgnoreCase))
                        rejectedCount++;
                    else
                        needsReviewCount++;
                }
                catch (Exception ex)
                {
                    invalidCount++;
                    issues.Add($"{entry.PromptId}: WAV read failed ({ex.Message}).");
                }
            }

            results.Add(new MmsLanguageDatasetReadiness(
                language.Item2,
                validCount,
                seenPrompts.Count,
                approvedCount,
                needsReviewCount,
                rejectedCount,
                invalidCount,
                duplicates,
                totalDuration,
                sampleRates.ToArray(),
                issues));
        }

        Directory.CreateDirectory(OutputRoot);
        var reportPath = Path.Combine(
            OutputRoot,
            "DatasetReadiness-" + DateTime.UtcNow.ToString("yyyyMMdd-HHmmss") + ".json");
        var report = new
        {
            createdUtc = DateTime.UtcNow,
            modelFamily = "Meta MMS VITS",
            guidance = "The cited public fine-tuning example describes roughly 80–150 samples. This is guidance, not a hard minimum.",
            languages = results,
            privacy = "Local manifest and WAV analysis only. No recordings were modified or uploaded."
        };
        await File.WriteAllTextAsync(
            reportPath,
            JsonSerializer.Serialize(report, JsonOptions),
            new UTF8Encoding(false));

        var readiness = new MmsDatasetReadiness(DateTime.UtcNow, results, reportPath);
        reportLine?.Invoke(readiness.ToSummary());
        return readiness;
    }

    public void OpenResultsFolder()
    {
        var folder = Directory.Exists(LastResultsDirectory)
            ? LastResultsDirectory
            : OutputRoot;
        Directory.CreateDirectory(folder);
        Process.Start(new ProcessStartInfo("explorer.exe", folder) { UseShellExecute = true });
    }

    private bool IsModelPresent(string languageDirectory)
    {
        var modelDirectory = Path.Combine(ModelsDirectory, languageDirectory);
        return File.Exists(Path.Combine(modelDirectory, "config.json")) &&
               File.Exists(Path.Combine(modelDirectory, "model.safetensors"));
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

    private static async Task RunProcessAsync(
        ProcessStartInfo startInfo,
        Action<string>? reportLine,
        string failureMessage)
    {
        using var process = new Process { StartInfo = startInfo };
        if (!process.Start())
            throw new InvalidOperationException($"Could not start process: {startInfo.FileName}");

        var stdoutTask = PumpOutputAsync(process.StandardOutput, reportLine);
        var stderrTask = PumpOutputAsync(process.StandardError, reportLine);
        await process.WaitForExitAsync();
        await Task.WhenAll(stdoutTask, stderrTask);
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"{failureMessage} Exit code: {process.ExitCode}. Review the log for details.");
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
