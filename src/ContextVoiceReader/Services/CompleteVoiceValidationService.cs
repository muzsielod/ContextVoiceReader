using System.Globalization;
using System.IO;
using System.Net;
using System.Text;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed record VoiceValidationRunResult(
    string ReportDirectory,
    string HtmlReportPath,
    string CsvReportPath,
    string JsonReportPath,
    string AsrCsvReportPath,
    int TotalPrompts,
    int Passed,
    int Review,
    int Failed,
    TimeSpan GenerationElapsed);

public sealed class VoiceValidationItem
{
    public string PromptId { get; init; } = "";
    public string Language { get; init; } = "";
    public string Status { get; init; } = "";
    public string Issues { get; init; } = "";
    public string ReferenceAudioPath { get; init; } = "";
    public string GeneratedAudioPath { get; init; } = "";
    public string ExpectedText { get; init; } = "";
    public string ReferenceTranscript { get; init; } = "";
    public string GeneratedTranscript { get; init; } = "";
    public string ReferenceDetectedLanguage { get; init; } = "";
    public string GeneratedDetectedLanguage { get; init; } = "";
    public string QualityStatus { get; init; } = "";

    public double ReferenceDurationSeconds { get; init; }
    public double GeneratedDurationSeconds { get; init; }
    public double ReferenceActiveSpeechSeconds { get; init; }
    public double GeneratedActiveSpeechSeconds { get; init; }
    public double ReferencePauseSeconds { get; init; }
    public double GeneratedPauseSeconds { get; init; }
    public double ReferenceLongestPauseSeconds { get; init; }
    public double GeneratedLongestPauseSeconds { get; init; }
    public double ReferenceWordsPerMinute { get; init; }
    public double GeneratedWordsPerMinute { get; init; }
    public double SpeechRateRatio { get; init; }

    public double? ReferenceWerPercent { get; init; }
    public double? GeneratedWerPercent { get; init; }
    public double? ReferenceCerPercent { get; init; }
    public double? GeneratedCerPercent { get; init; }
    public double? WerDeltaPercentagePoints { get; init; }
}

public sealed class CompleteVoiceValidationService
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase
    };

    private readonly DatasetManifestService _manifest;
    private readonly MossLocalV15Service _tts;
    private readonly GeneratedAudioQualityService _quality;
    private readonly OfflineSpeechRecognitionService _asr;
    private readonly SpeechTimingAnalyzer _timing = new();

    public CompleteVoiceValidationService(
        DatasetManifestService manifest,
        MossLocalV15Service tts,
        GeneratedAudioQualityService quality,
        OfflineSpeechRecognitionService asr)
    {
        _manifest = manifest;
        _tts = tts;
        _quality = quality;
        _asr = asr;
    }

    public async Task<VoiceValidationRunResult> RunAsync(
        Action<string>? reportLine = null,
        CancellationToken cancellationToken = default)
    {
        if (!_tts.IsPrepared)
            throw new InvalidOperationException("Prepare MOSS-TTS-Local-Transformer v1.5 first.");
        if (!_asr.IsPrepared)
            throw new InvalidOperationException("Prepare offline Whisper speech recognition first.");

        var runId = DateTime.Now.ToString("yyyyMMdd-HHmmss-fff", CultureInfo.InvariantCulture);
        var generatedRoot = Path.Combine(_manifest.RootDirectory, "Generated");
        var validationRoot = Path.Combine(generatedRoot, "Validation-" + runId);
        Directory.CreateDirectory(validationRoot);

        reportLine?.Invoke("Checking all indexed English and Hungarian source recordings...");
        var requests = await BuildRequestsAsync(validationRoot, runId, cancellationToken);
        reportLine?.Invoke($"Validated dataset index: {requests.Count} matched original recordings.");

        reportLine?.Invoke("Starting one persistent MOSS v1.5 CPU server. The model will be loaded once.");
        var generation = await _tts.GenerateBatchAsync(requests, reportLine, cancellationToken);
        var generationFailures = generation.Items.Where(item => !item.Success).ToDictionary(
            item => item.PromptId, StringComparer.OrdinalIgnoreCase);

        reportLine?.Invoke("Analyzing generated WAV integrity and signal quality...");
        var qualityItems = await _quality.AnalyzeDirectoryAsync(validationRoot);
        var matchedPairs = qualityItems
            .Where(item => !string.IsNullOrWhiteSpace(item.ExpectedText) &&
                           !string.IsNullOrWhiteSpace(item.ReferenceAudioPath) &&
                           File.Exists(item.ReferenceAudioPath) &&
                           File.Exists(item.FullPath))
            .ToArray();

        OfflineSpeechRecognitionRunResult? asrRun = null;
        if (matchedPairs.Length > 0)
        {
            reportLine?.Invoke($"Running offline Whisper comparison on {matchedPairs.Length} matched pairs...");
            asrRun = await _asr.ComparePairsAsync(matchedPairs, reportLine);
        }

        reportLine?.Invoke("Measuring speech activity, estimated pacing and pauses...");
        var qualityByPrompt = qualityItems
            .GroupBy(item => item.PromptId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase);
        var asrByPrompt = (asrRun?.Results ?? [])
            .GroupBy(item => item.PromptId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase);

        var finalItems = new List<VoiceValidationItem>(requests.Count);
        foreach (var request in requests)
        {
            cancellationToken.ThrowIfCancellationRequested();
            qualityByPrompt.TryGetValue(request.PromptId, out var qualityItem);
            asrByPrompt.TryGetValue(request.PromptId, out var asrItem);
            generationFailures.TryGetValue(request.PromptId, out var generationFailure);

            SpeechTimingMetrics? referenceTiming = null;
            SpeechTimingMetrics? generatedTiming = null;
            var timingErrors = new List<string>();

            if (File.Exists(request.ReferenceAudioPath))
            {
                try
                {
                    referenceTiming = await _timing.AnalyzeAsync(request.ReferenceAudioPath, request.Text);
                }
                catch (Exception ex)
                {
                    timingErrors.Add("Reference timing: " + ex.Message);
                }
            }

            if (File.Exists(request.OutputPath))
            {
                try
                {
                    generatedTiming = await _timing.AnalyzeAsync(request.OutputPath, request.Text);
                }
                catch (Exception ex)
                {
                    timingErrors.Add("Generated timing: " + ex.Message);
                }
            }

            var refWer = ParsePercent(asrItem?.ReferenceWerText);
            var genWer = ParsePercent(asrItem?.GeneratedWerText);
            var refCer = ParsePercent(asrItem?.ReferenceCerText);
            var genCer = ParsePercent(asrItem?.GeneratedCerText);
            double? werDelta = refWer.HasValue && genWer.HasValue ? genWer.Value - refWer.Value : null;
            var speechRateRatio = referenceTiming is { EstimatedEstimatedWordsPerMinute: > 0 } &&
                                  generatedTiming is { EstimatedWordsPerMinute: > 0 }
                ? generatedTiming.EstimatedWordsPerMinute / referenceTiming.EstimatedWordsPerMinute
                : 0;

            var issues = new List<string>();
            if (generationFailure is not null)
                issues.Add("Synthesis failed: " + generationFailure.Message);
            if (qualityItem is null)
                issues.Add("No generated WAV was produced or indexed.");
            else if (!string.Equals(qualityItem.Status, "PASS", StringComparison.OrdinalIgnoreCase))
                issues.Add("Audio QA: " + qualityItem.Status + " — " + qualityItem.Issues);

            if (asrItem is null)
                issues.Add("No Whisper result is available.");
            else
            {
                if (!string.IsNullOrWhiteSpace(asrItem.ReferenceError))
                    issues.Add("Original transcription error: " + asrItem.ReferenceError);
                if (!string.IsNullOrWhiteSpace(asrItem.GeneratedError))
                    issues.Add("Generated transcription error: " + asrItem.GeneratedError);
                if (!string.IsNullOrWhiteSpace(asrItem.ReferenceDetectedLanguage) &&
                    !LanguageMatches(asrItem.Language, asrItem.ReferenceDetectedLanguage))
                    issues.Add($"Whisper detected {asrItem.ReferenceDetectedLanguage} for the original reference, expected {asrItem.Language}.");
                if (!string.IsNullOrWhiteSpace(asrItem.GeneratedDetectedLanguage) &&
                    !LanguageMatches(asrItem.Language, asrItem.GeneratedDetectedLanguage))
                    issues.Add($"Whisper detected {asrItem.GeneratedDetectedLanguage}, expected {asrItem.Language}.");
                if (genWer.HasValue && genWer.Value > 20)
                    issues.Add($"Generated WER is high ({genWer.Value:F1}%).");
                if (werDelta.HasValue && werDelta.Value > 10)
                    issues.Add($"Generated WER is {werDelta.Value:F1} percentage points worse than the original.");
            }

            if (referenceTiming is null || generatedTiming is null)
                issues.AddRange(timingErrors);
            else if (speechRateRatio > 0 && (speechRateRatio < 0.70 || speechRateRatio > 1.40))
                issues.Add($"Estimated speaking rate differs substantially from the original ({speechRateRatio:F2}×).");

            var status = DetermineStatus(
                generationFailure is not null,
                qualityItem?.Status,
                asrItem,
                asrItem?.Language,
                genWer,
                werDelta,
                speechRateRatio,
                referenceTiming is null || generatedTiming is null);
            if (issues.Count == 0)
                issues.Add("No automated warning. Listen to the A/B pair before approving voice naturalness and identity.");

            finalItems.Add(new VoiceValidationItem
            {
                PromptId = request.PromptId,
                Language = request.Language.ToUpperInvariant(),
                Status = status,
                Issues = string.Join("; ", issues),
                ReferenceAudioPath = request.ReferenceAudioPath,
                GeneratedAudioPath = File.Exists(request.OutputPath) ? request.OutputPath : "",
                ExpectedText = request.Text,
                ReferenceTranscript = asrItem?.ReferenceTranscript ?? "",
                GeneratedTranscript = asrItem?.GeneratedTranscript ?? "",
                ReferenceDetectedLanguage = asrItem?.ReferenceDetectedLanguage ?? "",
                GeneratedDetectedLanguage = asrItem?.GeneratedDetectedLanguage ?? "",
                QualityStatus = qualityItem?.Status ?? "MISSING",
                ReferenceDurationSeconds = referenceTiming?.DurationSeconds ?? 0,
                GeneratedDurationSeconds = generatedTiming?.DurationSeconds ?? 0,
                ReferenceActiveSpeechSeconds = referenceTiming?.ActiveSpeechSeconds ?? 0,
                GeneratedActiveSpeechSeconds = generatedTiming?.ActiveSpeechSeconds ?? 0,
                ReferencePauseSeconds = referenceTiming?.PauseSeconds ?? 0,
                GeneratedPauseSeconds = generatedTiming?.PauseSeconds ?? 0,
                ReferenceLongestPauseSeconds = referenceTiming?.LongestPauseSeconds ?? 0,
                GeneratedLongestPauseSeconds = generatedTiming?.LongestPauseSeconds ?? 0,
                ReferenceWordsPerMinute = referenceTiming?.EstimatedWordsPerMinute ?? 0,
                GeneratedWordsPerMinute = generatedTiming?.EstimatedWordsPerMinute ?? 0,
                SpeechRateRatio = speechRateRatio,
                ReferenceWerPercent = refWer,
                GeneratedWerPercent = genWer,
                ReferenceCerPercent = refCer,
                GeneratedCerPercent = genCer,
                WerDeltaPercentagePoints = werDelta
            });
        }

        var reportDirectory = Path.Combine(generatedRoot, "ValidationReports", "Validation-" + runId);
        Directory.CreateDirectory(reportDirectory);
        var htmlPath = Path.Combine(reportDirectory, "index.html");
        var csvPath = Path.Combine(reportDirectory, "VoiceValidation.csv");
        var jsonPath = Path.Combine(reportDirectory, "VoiceValidation.json");

        await File.WriteAllTextAsync(htmlPath, BuildHtml(finalItems, generation, asrRun), new UTF8Encoding(false), cancellationToken);
        await File.WriteAllTextAsync(csvPath, BuildCsv(finalItems), new UTF8Encoding(true), cancellationToken);
        await File.WriteAllTextAsync(jsonPath, JsonSerializer.Serialize(new
        {
            model = "MOSS-TTS-Local-Transformer-v1.5 Q8_0",
            inference = "OpenMOSS 0.3.0 Vulkan build forced to CPU execution",
            speechRecognition = "Whisper large-v3-turbo CPU INT8",
            createdLocal = DateTimeOffset.Now,
            generationElapsedSeconds = generation.Elapsed.TotalSeconds,
            asrCsvReportPath = asrRun?.CsvReportPath ?? "",
            items = finalItems
        }, JsonOptions), new UTF8Encoding(false), cancellationToken);

        var passed = finalItems.Count(item => item.Status == "PASS");
        var review = finalItems.Count(item => item.Status == "REVIEW");
        var failed = finalItems.Count(item => item.Status == "FAIL");
        reportLine?.Invoke($"Complete validation report written: {htmlPath}");
        return new VoiceValidationRunResult(
            reportDirectory, htmlPath, csvPath, jsonPath, asrRun?.CsvReportPath ?? "",
            finalItems.Count, passed, review, failed, generation.Elapsed);
    }

    private async Task<List<MossV15BatchRequest>> BuildRequestsAsync(
        string validationRoot,
        string runId,
        CancellationToken cancellationToken)
    {
        var requests = new List<MossV15BatchRequest>(47);
        foreach (var language in new[] { "en", "hu" })
        {
            var prompts = PromptLibrary.Load(language);
            var entries = await _manifest.LoadRecordingsAsync(language);
            var grouped = entries.GroupBy(item => item.PromptId, StringComparer.OrdinalIgnoreCase);
            var duplicateIds = grouped.Where(group => group.Count() > 1).Select(group => group.Key).ToArray();
            if (duplicateIds.Length > 0)
                throw new InvalidOperationException(
                    $"{language.ToUpperInvariant()} dataset has duplicate manifest entries: {string.Join(", ", duplicateIds)}");

            var byPrompt = entries.ToDictionary(item => item.PromptId, StringComparer.OrdinalIgnoreCase);
            var missing = prompts.Where(prompt => !byPrompt.ContainsKey(prompt.Id)).Select(prompt => prompt.Id).ToArray();
            if (missing.Length > 0)
                throw new InvalidOperationException(
                    $"{language.ToUpperInvariant()} dataset is incomplete. Missing manifest entries: {string.Join(", ", missing)}");

            var batchDirectory = Path.Combine(validationRoot, $"Batch-{language}-{runId}");
            Directory.CreateDirectory(batchDirectory);

            foreach (var prompt in prompts)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var entry = byPrompt[prompt.Id];
                var referencePath = Path.GetFullPath(Path.Combine(_manifest.RootDirectory, entry.RelativePath));
                if (!File.Exists(referencePath))
                    throw new FileNotFoundException($"Original recording for {prompt.Id} is missing.", referencePath);

                requests.Add(new MossV15BatchRequest(
                    prompt.Id,
                    language,
                    referencePath,
                    prompt.Text,
                    Path.Combine(batchDirectory, prompt.Id + ".wav")));
            }
        }

        if (requests.Count != 47)
            throw new InvalidOperationException($"Expected exactly 47 pilot prompts (22 EN + 25 HU), found {requests.Count}.");

        return requests;
    }

    private static string DetermineStatus(
        bool generationFailed,
        string? qualityStatus,
        SpeechRecognitionResult? asr,
        string? language,
        double? generatedWer,
        double? werDelta,
        double speechRateRatio,
        bool timingIncomplete)
    {
        if (generationFailed ||
            string.Equals(qualityStatus, "FAIL", StringComparison.OrdinalIgnoreCase) ||
            asr is null ||
            !string.IsNullOrWhiteSpace(asr.GeneratedError))
            return "FAIL";

        if (!string.IsNullOrWhiteSpace(asr.GeneratedDetectedLanguage) &&
            !LanguageMatches(language ?? "", asr.GeneratedDetectedLanguage))
            return "FAIL";

        if (!string.IsNullOrWhiteSpace(asr.ReferenceError) ||
            !string.IsNullOrWhiteSpace(asr.ReferenceDetectedLanguage) &&
            !LanguageMatches(language ?? "", asr.ReferenceDetectedLanguage))
            return "REVIEW";

        if (generatedWer is > 50 || werDelta is > 35)
            return "FAIL";

        if (!string.Equals(qualityStatus, "PASS", StringComparison.OrdinalIgnoreCase) ||
            generatedWer is null || generatedWer > 10 ||
            werDelta is > 5 || timingIncomplete ||
            speechRateRatio > 0 && (speechRateRatio < 0.70 || speechRateRatio > 1.40))
            return "REVIEW";

        return "PASS";
    }

    private static bool LanguageMatches(string expected, string detected) =>
        expected.StartsWith("HU", StringComparison.OrdinalIgnoreCase)
            ? detected.Equals("hu", StringComparison.OrdinalIgnoreCase)
            : detected.Equals("en", StringComparison.OrdinalIgnoreCase);

    private static double? ParsePercent(string? value)
    {
        if (string.IsNullOrWhiteSpace(value)) return null;
        var normalized = value.Replace("%", "", StringComparison.Ordinal)
            .Replace("pp", "", StringComparison.OrdinalIgnoreCase)
            .Trim();
        return double.TryParse(normalized, NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
            ? number
            : null;
    }

    private static string BuildCsv(IEnumerable<VoiceValidationItem> items)
    {
        var builder = new StringBuilder();
        builder.AppendLine("Status,Language,PromptId,QualityStatus,ReferenceDurationSeconds,GeneratedDurationSeconds,ReferenceWPM,GeneratedWPM,SpeechRateRatio,ReferencePauseSeconds,GeneratedPauseSeconds,ReferenceWERPercent,GeneratedWERPercent,WERDeltaPercentagePoints,ReferenceDetectedLanguage,GeneratedDetectedLanguage,Issues,ExpectedText,ReferenceTranscript,GeneratedTranscript,ReferenceAudioPath,GeneratedAudioPath");
        foreach (var item in items)
        {
            var fields = new[]
            {
                item.Status, item.Language, item.PromptId, item.QualityStatus,
                N(item.ReferenceDurationSeconds), N(item.GeneratedDurationSeconds),
                N(item.ReferenceWordsPerMinute), N(item.GeneratedWordsPerMinute), N(item.SpeechRateRatio),
                N(item.ReferencePauseSeconds), N(item.GeneratedPauseSeconds),
                N(item.ReferenceWerPercent), N(item.GeneratedWerPercent), N(item.WerDeltaPercentagePoints),
                item.ReferenceDetectedLanguage, item.GeneratedDetectedLanguage, item.Issues,
                item.ExpectedText, item.ReferenceTranscript, item.GeneratedTranscript,
                item.ReferenceAudioPath, item.GeneratedAudioPath
            };
            builder.AppendLine(string.Join(",", fields.Select(Csv)));
        }
        return builder.ToString();
    }

    private static string BuildHtml(
        IReadOnlyCollection<VoiceValidationItem> items,
        MossV15BatchRunResult generation,
        OfflineSpeechRecognitionRunResult? asrRun)
    {
        var passed = items.Count(item => item.Status == "PASS");
        var review = items.Count(item => item.Status == "REVIEW");
        var failed = items.Count(item => item.Status == "FAIL");
        var builder = new StringBuilder();
        builder.Append("""
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ContextVoiceReader — Complete voice validation</title>
<style>
:root{color-scheme:light}body{font:15px/1.5 "Segoe UI",Arial,sans-serif;margin:32px;color:#18212b;background:#f6f8fb}
h1{margin-bottom:4px}h2{margin-top:30px}.muted{color:#5d6b79}.summary{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}
.card{background:#fff;border:1px solid #dce3ea;border-radius:10px;padding:14px 18px;min-width:120px}.value{font-size:26px;font-weight:700}
table{width:100%;border-collapse:collapse;background:#fff;font-size:13px}th,td{padding:9px;border-bottom:1px solid #e6ebf0;text-align:left;vertical-align:top}
th{background:#edf2f7;position:sticky;top:0}tr:hover{background:#f9fbfd}.PASS{color:#167443;font-weight:700}.REVIEW{color:#93630b;font-weight:700}.FAIL{color:#b42318;font-weight:700}
details{margin:8px 0;background:#fff;border:1px solid #dce3ea;border-radius:8px;padding:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere}
code{font-size:12px}.wrap{overflow-x:auto}.note{background:#fff8e6;border:1px solid #f0dfab;padding:12px;border-radius:8px}
</style></head><body>
<h1>ContextVoiceReader — Complete voice validation</h1>
<p class="muted">MOSS-TTS-Local-Transformer v1.5 Q8 · OpenMOSS 0.3.0 · CPU inference · Offline Whisper large-v3-turbo</p>
""");
        builder.Append("<p>Generation time: ").Append(H(generation.Elapsed.ToString(@"hh\:mm\:ss")))
            .Append(" · local inference server: 127.0.0.1:").Append(generation.ServerPort).Append("</p>");
        builder.Append("<div class=\"summary\">")
            .Append(Card("PASS", passed, ""))
            .Append(Card("REVIEW", review, ""))
            .Append(Card("FAIL", failed, ""))
            .Append(Card("PROMPTS", items.Count, ""))
            .Append("</div>");
        builder.Append("""
<div class="note"><strong>Interpretation:</strong> WER/CER measure transcript agreement, not phoneme-perfect pronunciation.
Speech-active time and words-per-minute are threshold-based estimates, not forced alignment. The automated checks do not prove
naturalness or speaker identity. Listen to the original/generated A/B pairs before accepting a voice match. All audio and reports remain local.
</div>
<h2>Prompt results</h2><div class="wrap"><table><thead><tr>
<th>Result</th><th>Language / prompt</th><th>Audio QA</th><th>Duration A → B</th>
<th>Estimated WPM A → B</th><th>Speed ratio</th><th>WER A → B</th><th>CER A → B</th><th>Language detected</th><th>Issues</th>
</tr></thead><tbody>
""");
        foreach (var item in items.OrderBy(item => item.Language).ThenBy(item => item.PromptId))
        {
            builder.Append("<tr><td class=\"").Append(H(item.Status)).Append("\">").Append(H(item.Status)).Append("</td><td>")
                .Append(H(item.Language)).Append(" / ").Append(H(item.PromptId)).Append("</td><td>")
                .Append(H(item.QualityStatus)).Append("</td><td>")
                .Append(N(item.ReferenceDurationSeconds)).Append("s → ").Append(N(item.GeneratedDurationSeconds)).Append("s</td><td>")
                .Append(N(item.ReferenceWordsPerMinute)).Append(" → ").Append(N(item.GeneratedWordsPerMinute)).Append("</td><td>")
                .Append(item.SpeechRateRatio > 0 ? N(item.SpeechRateRatio) + "×" : "—").Append("</td><td>")
                .Append(item.ReferenceWerPercent.HasValue ? N(item.ReferenceWerPercent.Value) + "%" : "—")
                .Append(" → ").Append(item.GeneratedWerPercent.HasValue ? N(item.GeneratedWerPercent.Value) + "%" : "—")
                .Append("</td><td>").Append(item.ReferenceCerPercent.HasValue ? N(item.ReferenceCerPercent.Value) + "%" : "—")
                .Append(" → ").Append(item.GeneratedCerPercent.HasValue ? N(item.GeneratedCerPercent.Value) + "%" : "—")
                .Append("</td><td>").Append(H(item.ReferenceDetectedLanguage)).Append(" → ")
                .Append(H(item.GeneratedDetectedLanguage)).Append("</td><td>").Append(H(item.Issues)).Append("</td></tr>");
        }
        builder.Append("</tbody></table></div><h2>Transcript details</h2>");
        foreach (var item in items.OrderBy(item => item.Language).ThenBy(item => item.PromptId))
        {
            builder.Append("<details><summary><strong class=\"").Append(H(item.Status)).Append("\">")
                .Append(H(item.Status)).Append("</strong> — ").Append(H(item.Language)).Append(" / ")
                .Append(H(item.PromptId)).Append("</summary><p><strong>Expected:</strong> ")
                .Append(H(item.ExpectedText)).Append("</p><p><strong>Original transcript:</strong><br>")
                .Append(H(item.ReferenceTranscript)).Append("</p><p><strong>Generated transcript:</strong><br>")
                .Append(H(item.GeneratedTranscript)).Append("</p><p><strong>Audio:</strong> <a href=\"")
                .Append(H(new Uri(Path.GetFullPath(item.ReferenceAudioPath)).AbsoluteUri)).Append("\">Original A</a>");
            if (!string.IsNullOrWhiteSpace(item.GeneratedAudioPath))
                builder.Append(" · <a href=\"").Append(H(new Uri(Path.GetFullPath(item.GeneratedAudioPath)).AbsoluteUri)).Append("\">Generated B</a>");
            builder.Append("</p><p class=\"muted\">")
                .Append("Active speech A/B: ").Append(N(item.ReferenceActiveSpeechSeconds)).Append("s / ")
                .Append(N(item.GeneratedActiveSpeechSeconds)).Append("s · pauses A/B: ")
                .Append(N(item.ReferencePauseSeconds)).Append("s / ").Append(N(item.GeneratedPauseSeconds)).Append("s · longest pause A/B: ")
                .Append(N(item.ReferenceLongestPauseSeconds)).Append("s / ").Append(N(item.GeneratedLongestPauseSeconds)).Append("s")
                .Append("</p></details>");
        }
        builder.Append("<h2>Raw recognizer report</h2>");
        if (asrRun is not null)
        {
            builder.Append("<p><a href=\"").Append(H(new Uri(Path.GetFullPath(asrRun.CsvReportPath)).AbsoluteUri))
                .Append("\">Whisper CSV</a> · <a href=\"")
                .Append(H(new Uri(Path.GetFullPath(asrRun.JsonReportPath)).AbsoluteUri))
                .Append("\">Whisper JSON</a></p>");
        }
        else
        {
            builder.Append("<p>Whisper did not return a comparison report.</p>");
        }
        builder.Append("<p class=\"muted\">Created locally: ").Append(DateTimeOffset.Now.ToString("yyyy-MM-dd HH:mm:ss zzz"))
            .Append("</p></body></html>");
        return builder.ToString();
    }

    private static string Card(string label, int value, string suffix) =>
        $"<div class=\"card\"><div class=\"muted\">{H(label)}</div><div class=\"value\">{value}{H(suffix)}</div></div>";

    private static string H(string? text) => WebUtility.HtmlEncode(text ?? "");
    private static string Csv(string? value) => "\"" + (value ?? "").Replace("\"", "\"\"") + "\"";
    private static string N(double value) => value.ToString("F1", CultureInfo.InvariantCulture);
    private static string N(double? value) => value.HasValue ? N(value.Value) : "";

}
