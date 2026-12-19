using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed record OfflineSpeechRecognitionRunResult(
    IReadOnlyList<SpeechRecognitionResult> Results,
    string ReportDirectory,
    string CsvReportPath,
    string JsonReportPath);

public sealed class OfflineSpeechRecognitionService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true
    };

    private readonly string _localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

    public string RuntimeRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "ModelRuntime", "Whisper-ASR");

    public string PythonExecutable => Path.Combine(RuntimeRoot, "venv", "Scripts", "python.exe");

    public string ModelDirectory => Path.Combine(RuntimeRoot, "model");

    public string OutputDirectory => Path.Combine(
        _localAppData, "ContextVoiceReader", "VoiceData", "Generated", "ASRReports");

    public string MossRuntimeRoot => Path.Combine(
        _localAppData, "ContextVoiceReader", "ModelRuntime", "MOSS-TTS-Nano");

    public string PrivateUvExecutable => Path.Combine(RuntimeRoot, "tools", "uv", "uv.exe");
    public string PrivatePythonDirectory => Path.Combine(RuntimeRoot, "python");

    public bool IsPrepared =>
        File.Exists(PythonExecutable) &&
        File.Exists(PrivateUvExecutable) &&
        Directory.Exists(PrivatePythonDirectory) &&
        File.Exists(Path.Combine(RuntimeRoot, "offline-whisper-install.json")) &&
        File.Exists(Path.Combine(ModelDirectory, "config.json")) &&
        File.Exists(Path.Combine(ModelDirectory, "model.bin")) &&
        File.Exists(Path.Combine(ModelDirectory, "tokenizer.json")) &&
        File.Exists(Path.Combine(ModelDirectory, "preprocessor_config.json"));

    public string GetStatusText() => IsPrepared
        ? "Offline Whisper large-v3-turbo is installed (CPU INT8)."
        : "Offline speech recognition is not prepared yet. Prepare the local model once; recordings remain on this PC.";

    public async Task PrepareAsync(Action<string>? reportLine = null)
    {
        var setupScript = Path.Combine(AppContext.BaseDirectory, "tools", "Setup-OfflineWhisper.ps1");
        if (!File.Exists(setupScript))
            throw new FileNotFoundException("The offline speech-recognition setup script was not found.", setupScript);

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

        var result = await RunProcessAsync(startInfo, reportLine);
        if (result.ExitCode != 0)
            throw new InvalidOperationException("Offline Whisper setup failed. " + FormatProcessErrors(result.Errors));

        if (!IsPrepared)
            throw new InvalidOperationException("The setup script ended, but the expected Whisper model files are missing.");
    }

    public async Task<OfflineSpeechRecognitionRunResult> ComparePairsAsync(
        IReadOnlyCollection<GeneratedAudioQualityItem> sourceItems,
        Action<string>? reportLine = null)
    {
        if (!IsPrepared)
            throw new InvalidOperationException("Prepare offline speech recognition first.");

        var pairs = sourceItems
            .Where(item =>
                (item.Language.Equals("EN", StringComparison.OrdinalIgnoreCase) ||
                 item.Language.Equals("HU", StringComparison.OrdinalIgnoreCase)) &&
                !string.IsNullOrWhiteSpace(item.ExpectedText) &&
                !string.IsNullOrWhiteSpace(item.ReferenceAudioPath) &&
                File.Exists(item.ReferenceAudioPath) &&
                File.Exists(item.FullPath))
            .OrderBy(item => item.Language, StringComparer.OrdinalIgnoreCase)
            .ThenBy(item => item.PromptId, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (pairs.Length == 0)
            throw new InvalidOperationException("No matched original/generated batch pairs are available. Run the generated-audio scan first.");

        var runId = DateTime.Now.ToString("yyyyMMdd-HHmmss-fff", CultureInfo.InvariantCulture);
        var reportDirectory = Path.Combine(OutputDirectory, "Whisper-" + runId);
        Directory.CreateDirectory(reportDirectory);

        var inputDirectory = Path.Combine(RuntimeRoot, "work");
        Directory.CreateDirectory(inputDirectory);
        var inputPath = Path.Combine(inputDirectory, "asr-input-" + runId + ".json");
        var jsonReportPath = Path.Combine(reportDirectory, "WhisperComparison-" + runId + ".json");
        var csvReportPath = Path.Combine(reportDirectory, "WhisperComparison-" + runId + ".csv");

        var manifest = new
        {
            items = pairs.Select(item => new
            {
                promptId = item.PromptId,
                language = item.Language.Equals("HU", StringComparison.OrdinalIgnoreCase) ? "hu" : "en",
                referenceAudioPath = Path.GetFullPath(item.ReferenceAudioPath),
                generatedAudioPath = Path.GetFullPath(item.FullPath)
            }).ToArray()
        };

        await File.WriteAllTextAsync(inputPath, JsonSerializer.Serialize(manifest, JsonOptions), new UTF8Encoding(false));

        try
        {
            var script = Path.Combine(AppContext.BaseDirectory, "tools", "Transcribe-OfflineWhisper.py");
            if (!File.Exists(script))
                throw new FileNotFoundException("The offline Whisper transcription script was not found.", script);

            var startInfo = CreateProcessStartInfo(PythonExecutable);
            startInfo.WorkingDirectory = RuntimeRoot;
            startInfo.ArgumentList.Add(script);
            startInfo.ArgumentList.Add("--model-directory");
            startInfo.ArgumentList.Add(ModelDirectory);
            startInfo.ArgumentList.Add("--input-manifest");
            startInfo.ArgumentList.Add(inputPath);
            startInfo.ArgumentList.Add("--output-json");
            startInfo.ArgumentList.Add(jsonReportPath);
            startInfo.ArgumentList.Add("--cpu-threads");
            startInfo.ArgumentList.Add("8");
            startInfo.Environment["HF_HUB_OFFLINE"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_TELEMETRY"] = "1";
            startInfo.Environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1";
            startInfo.Environment["TOKENIZERS_PARALLELISM"] = "false";
            startInfo.Environment["OMP_NUM_THREADS"] = "8";
            startInfo.Environment["OMP_WAIT_POLICY"] = "PASSIVE";

            reportLine?.Invoke($"Transcribing {pairs.Length} original/generated pairs locally (up to {pairs.Length * 2} WAV files)…");
            var processResult = await RunProcessAsync(startInfo, reportLine);

            if (!File.Exists(jsonReportPath))
                throw new InvalidOperationException(
                    "Whisper did not produce its result JSON. " + FormatProcessErrors(processResult.Errors));

            var outputText = await File.ReadAllTextAsync(jsonReportPath);
            var batchOutput = JsonSerializer.Deserialize<WhisperBatchOutput>(outputText, JsonOptions)
                ?? throw new InvalidOperationException("Whisper returned an empty result file.");

            var resultsByGeneratedPath = batchOutput.Results
                .Where(result => !string.IsNullOrWhiteSpace(result.GeneratedAudioPath))
                .GroupBy(result => Path.GetFullPath(result.GeneratedAudioPath), StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase);

            var results = new List<SpeechRecognitionResult>(pairs.Length);
            foreach (var item in pairs)
            {
                resultsByGeneratedPath.TryGetValue(Path.GetFullPath(item.FullPath), out var output);
                output ??= new WhisperPairOutput
                {
                    PromptId = item.PromptId,
                    Language = item.Language.Equals("HU", StringComparison.OrdinalIgnoreCase) ? "hu" : "en",
                    ReferenceAudioPath = item.ReferenceAudioPath,
                    GeneratedAudioPath = item.FullPath,
                    Reference = new WhisperAudioOutput { Error = "No transcription result was returned." },
                    Generated = new WhisperAudioOutput { Error = "No transcription result was returned." }
                };

                results.Add(BuildResult(item, output));
            }

            var csv = BuildCsv(results);
            await File.WriteAllTextAsync(csvReportPath, csv, new UTF8Encoding(true));

            if (processResult.ExitCode != 0)
                reportLine?.Invoke("Whisper completed with one or more file-level errors. See the report for details.");

            return new OfflineSpeechRecognitionRunResult(results, reportDirectory, csvReportPath, jsonReportPath);
        }
        finally
        {
            try
            {
                if (File.Exists(inputPath)) File.Delete(inputPath);
            }
            catch
            {
                // A stale local input manifest can be removed manually; it contains paths and prompt text only.
            }
        }
    }

    public static string BuildCsv(IEnumerable<SpeechRecognitionResult> results)
    {
        var builder = new StringBuilder();
        builder.AppendLine(
            "PromptId,Language,ReferenceFile,GeneratedFile,ReferenceWERPercent,GeneratedWERPercent,WERDeltaPercentagePoints,ReferenceCERPercent,GeneratedCERPercent,ReferenceDetectedLanguage,GeneratedDetectedLanguage,ReferenceLanguageProbability,GeneratedLanguageProbability,ReferenceAverageLogProbability,GeneratedAverageLogProbability,ReferenceError,GeneratedError,ExpectedText,ReferenceTranscript,GeneratedTranscript,ComparisonNote");

        foreach (var result in results)
        {
            var fields = new[]
            {
                result.PromptId,
                result.Language,
                result.ReferenceFileName,
                result.GeneratedFileName,
                result.ReferenceWerText,
                result.GeneratedWerText,
                result.WerDeltaText,
                result.ReferenceCerText,
                result.GeneratedCerText,
                result.ReferenceDetectedLanguage,
                result.GeneratedDetectedLanguage,
                result.ReferenceLanguageProbabilityText,
                result.GeneratedLanguageProbabilityText,
                result.ReferenceAverageLogProbabilityText,
                result.GeneratedAverageLogProbabilityText,
                result.ReferenceError,
                result.GeneratedError,
                result.ExpectedText,
                result.ReferenceTranscript,
                result.GeneratedTranscript,
                result.ComparisonNote
            };
            builder.AppendLine(string.Join(",", fields.Select(EscapeCsv)));
        }

        return builder.ToString();
    }

    private static SpeechRecognitionResult BuildResult(GeneratedAudioQualityItem item, WhisperPairOutput output)
    {
        var expectedLanguage = item.Language.Equals("HU", StringComparison.OrdinalIgnoreCase) ? "hu" : "en";
        var referenceMetrics = CalculateMetrics(item.ExpectedText, output.Reference.Transcript);
        var generatedMetrics = CalculateMetrics(item.ExpectedText, output.Generated.Transcript);

        var delta = referenceMetrics.WordErrorRate is not null && generatedMetrics.WordErrorRate is not null
            ? generatedMetrics.WordErrorRate.Value - referenceMetrics.WordErrorRate.Value
            : (double?)null;

        string note;
        if (!string.IsNullOrWhiteSpace(output.Reference.Error) || !string.IsNullOrWhiteSpace(output.Generated.Error))
        {
            note = "One or both audio files could not be transcribed.";
        }
        else if (!string.Equals(output.Reference.DetectedLanguage, expectedLanguage, StringComparison.OrdinalIgnoreCase) ||
                 !string.Equals(output.Generated.DetectedLanguage, expectedLanguage, StringComparison.OrdinalIgnoreCase))
        {
            note = "Whisper detected a different language; review this pair manually.";
        }
        else if (delta is > 0.01)
        {
            note = "Generated transcript has a higher WER than the original reference.";
        }
        else if (delta is < -0.01)
        {
            note = "Generated transcript has a lower WER than the original reference.";
        }
        else
        {
            note = "Original and generated WER are similar.";
        }

        return new SpeechRecognitionResult
        {
            PromptId = item.PromptId,
            Language = item.Language,
            ReferenceFileName = item.ReferenceFileName,
            GeneratedFileName = item.FileName,
            ExpectedText = item.ExpectedText,
            ReferenceWerText = FormatPercent(referenceMetrics.WordErrorRate),
            GeneratedWerText = FormatPercent(generatedMetrics.WordErrorRate),
            WerDeltaText = delta is null ? "—" : $"{delta.Value:+0.0;-0.0;0.0} pp",
            ReferenceCerText = FormatPercent(referenceMetrics.CharacterErrorRate),
            GeneratedCerText = FormatPercent(generatedMetrics.CharacterErrorRate),
            ReferenceTranscript = output.Reference.Transcript ?? "",
            GeneratedTranscript = output.Generated.Transcript ?? "",
            ReferenceDetectedLanguage = output.Reference.DetectedLanguage ?? "",
            GeneratedDetectedLanguage = output.Generated.DetectedLanguage ?? "",
            ReferenceLanguageProbabilityText = FormatProbability(output.Reference.LanguageProbability),
            GeneratedLanguageProbabilityText = FormatProbability(output.Generated.LanguageProbability),
            ReferenceAverageLogProbabilityText = FormatOptionalNumber(output.Reference.AverageLogProbability),
            GeneratedAverageLogProbabilityText = FormatOptionalNumber(output.Generated.AverageLogProbability),
            ReferenceError = output.Reference.Error ?? "",
            GeneratedError = output.Generated.Error ?? "",
            ComparisonNote = note
        };
    }

    private static string FormatPercent(double? value) =>
        value is null ? "—" : $"{value.Value:F1}%";

    private static string FormatProbability(double? value) =>
        value is null ? "—" : $"{value.Value:P0}";

    private static string FormatOptionalNumber(double? value) =>
        value is null ? "—" : value.Value.ToString("F2", CultureInfo.InvariantCulture);

    private static TextMetrics CalculateMetrics(string expectedText, string actualText)
    {
        var expectedWords = Normalize(expectedText).Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var actualWords = Normalize(actualText).Split(' ', StringSplitOptions.RemoveEmptyEntries);

        if (expectedWords.Length == 0)
            return new TextMetrics(null, null);

        // An empty hypothesis is a complete miss, not an unavailable score.
        if (actualWords.Length == 0)
            return new TextMetrics(100.0, 100.0);

        var wordDistance = CalculateEditMetrics(expectedWords, actualWords);
        var wordErrorRate = 100.0 * (wordDistance.Substitutions + wordDistance.Deletions + wordDistance.Insertions)
            / expectedWords.Length;

        // CER is calculated over normalized characters including word spaces.
        var expectedCharacters = Normalize(expectedText);
        var actualCharacters = Normalize(actualText);
        var characterDistance = CalculateEditMetrics(
            expectedCharacters.Select(character => character.ToString()).ToArray(),
            actualCharacters.Select(character => character.ToString()).ToArray());
        var characterErrorRate = 100.0 * (characterDistance.Substitutions + characterDistance.Deletions + characterDistance.Insertions)
            / expectedCharacters.Length;

        return new TextMetrics(wordErrorRate, characterErrorRate);
    }

    private static string Normalize(string value)
    {
        var normalized = (value ?? "").Normalize(NormalizationForm.FormC).ToLowerInvariant();
        var builder = new StringBuilder(normalized.Length);
        var previousWasSpace = true;

        foreach (var character in normalized)
        {
            if (char.IsLetterOrDigit(character) || CharUnicodeInfo.GetUnicodeCategory(character) == UnicodeCategory.NonSpacingMark)
            {
                builder.Append(character);
                previousWasSpace = false;
            }
            else if (!previousWasSpace)
            {
                builder.Append(' ');
                previousWasSpace = true;
            }
        }

        return builder.ToString().Trim();
    }

    private static EditMetrics CalculateEditMetrics(IReadOnlyList<string> expected, IReadOnlyList<string> actual)
    {
        var rows = expected.Count + 1;
        var columns = actual.Count + 1;
        var distance = new int[rows, columns];

        for (var row = 0; row < rows; row++) distance[row, 0] = row;
        for (var column = 0; column < columns; column++) distance[0, column] = column;

        for (var row = 1; row < rows; row++)
        {
            for (var column = 1; column < columns; column++)
            {
                var substitutionCost = expected[row - 1] == actual[column - 1] ? 0 : 1;
                distance[row, column] = Math.Min(
                    Math.Min(distance[row - 1, column] + 1, distance[row, column - 1] + 1),
                    distance[row - 1, column - 1] + substitutionCost);
            }
        }

        var substitutions = 0;
        var deletions = 0;
        var insertions = 0;
        var i = expected.Count;
        var j = actual.Count;

        while (i > 0 || j > 0)
        {
            if (i > 0 && j > 0 && expected[i - 1] == actual[j - 1] &&
                distance[i, j] == distance[i - 1, j - 1])
            {
                i--;
                j--;
                continue;
            }

            if (i > 0 && j > 0 &&
                distance[i, j] == distance[i - 1, j - 1] + 1)
            {
                substitutions++;
                i--;
                j--;
                continue;
            }

            if (i > 0 && distance[i, j] == distance[i - 1, j] + 1)
            {
                deletions++;
                i--;
                continue;
            }

            if (j > 0 && distance[i, j] == distance[i, j - 1] + 1)
            {
                insertions++;
                j--;
                continue;
            }

            throw new InvalidOperationException("Could not backtrace the speech-recognition edit distance.");
        }

        return new EditMetrics(substitutions, deletions, insertions);
    }

    private static string EscapeCsv(string value) =>
        "\"" + (value ?? "").Replace("\"", "\"\"") + "\"";

    private static ProcessStartInfo CreateProcessStartInfo(string executable)
    {
        return new ProcessStartInfo
        {
            FileName = executable,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
    }

    private static async Task<(int ExitCode, List<string> Errors)> RunProcessAsync(
        ProcessStartInfo startInfo,
        Action<string>? reportLine)
    {
        using var process = new Process { StartInfo = startInfo };
        var errors = new ConcurrentQueue<string>();

        if (!process.Start())
            throw new InvalidOperationException($"Could not start process: {startInfo.FileName}");

        var stdoutTask = PumpLinesAsync(process.StandardOutput, reportLine, null);
        var stderrTask = PumpLinesAsync(process.StandardError, reportLine, errors);
        await process.WaitForExitAsync();
        await Task.WhenAll(stdoutTask, stderrTask);

        return (process.ExitCode, errors.ToList());
    }

    private static async Task PumpLinesAsync(
        StreamReader reader,
        Action<string>? reportLine,
        ConcurrentQueue<string>? errors)
    {
        while (await reader.ReadLineAsync() is { } line)
        {
            if (errors is not null && !string.IsNullOrWhiteSpace(line))
                errors.Enqueue(line);

            reportLine?.Invoke(line);
        }
    }

    private static string FormatProcessErrors(IReadOnlyList<string> errors) =>
        errors.Count == 0
            ? "See the offline speech-recognition log for details."
            : string.Join(Environment.NewLine, errors.TakeLast(12));

    private sealed record TextMetrics(double? WordErrorRate, double? CharacterErrorRate);
    private sealed record EditMetrics(int Substitutions, int Deletions, int Insertions);

    private sealed class WhisperBatchOutput
    {
        public List<WhisperPairOutput> Results { get; set; } = [];
    }

    private sealed class WhisperPairOutput
    {
        public string PromptId { get; set; } = "";
        public string Language { get; set; } = "";
        public string ReferenceAudioPath { get; set; } = "";
        public string GeneratedAudioPath { get; set; } = "";
        public WhisperAudioOutput Reference { get; set; } = new();
        public WhisperAudioOutput Generated { get; set; } = new();
    }

    private sealed class WhisperAudioOutput
    {
        public string Transcript { get; set; } = "";
        public string DetectedLanguage { get; set; } = "";
        public double? LanguageProbability { get; set; }
        public double? AverageLogProbability { get; set; }
        public double? AverageNoSpeechProbability { get; set; }
        public int SegmentCount { get; set; }
        public double ProcessingSeconds { get; set; }
        public string Error { get; set; } = "";
    }
}
