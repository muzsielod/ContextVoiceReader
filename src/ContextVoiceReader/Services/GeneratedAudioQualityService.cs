using System.IO;
using System.Globalization;
using System.Text;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed class GeneratedAudioQualityService
{
    public async Task<IReadOnlyList<GeneratedAudioQualityItem>> AnalyzeDirectoryAsync(string rootDirectory)
    {
        if (!Directory.Exists(rootDirectory))
            return [];

        var promptMaps = new Dictionary<string, Dictionary<string, RecordingPrompt>>(StringComparer.OrdinalIgnoreCase)
        {
            ["en"] = PromptLibrary.Load("en").ToDictionary(x => x.Id, StringComparer.OrdinalIgnoreCase),
            ["hu"] = PromptLibrary.Load("hu").ToDictionary(x => x.Id, StringComparer.OrdinalIgnoreCase)
        };

        var manifest = new DatasetManifestService();
        var referenceEntries = new Dictionary<string, Dictionary<string, RecordingEntry>>(StringComparer.OrdinalIgnoreCase);
        foreach (var languageCode in new[] { "en", "hu" })
        {
            var entries = await manifest.LoadRecordingsAsync(languageCode);
            referenceEntries[languageCode] = entries
                .GroupBy(x => x.PromptId, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.First(), StringComparer.OrdinalIgnoreCase);
        }

        var files = Directory.EnumerateFiles(rootDirectory, "*.wav", SearchOption.AllDirectories)
            .OrderBy(x => x, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var results = new List<GeneratedAudioQualityItem>(files.Length);
        foreach (var file in files)
        {
            var fullPath = Path.GetFullPath(file);
            var (language, promptId) = IdentifyBatchItem(fullPath);
            var expectedText = "";
            var referencePath = "";
            var referenceDurationSeconds = 0d;
            if ((language == "en" || language == "hu") &&
                !string.IsNullOrWhiteSpace(promptId) &&
                promptMaps[language].TryGetValue(promptId, out var prompt))
            {
                expectedText = prompt.Text;
            }
            if ((language == "en" || language == "hu") &&
                !string.IsNullOrWhiteSpace(promptId) &&
                referenceEntries[language].TryGetValue(promptId, out var referenceEntry))
            {
                referencePath = Path.GetFullPath(Path.Combine(manifest.RootDirectory, referenceEntry.RelativePath));
                referenceDurationSeconds = referenceEntry.DurationSeconds;
            }

            try
            {
                var analysis = await WaveFileAnalyzer.AnalyzeAsync(fullPath);
                var issues = Evaluate(analysis);
                var status = analysis.Duration < TimeSpan.FromMilliseconds(500) || analysis.RmsDbfs <= -58
                    ? "FAIL"
                    : issues.Count == 0 ? "PASS" : "REVIEW";

                results.Add(new GeneratedAudioQualityItem
                {
                    FullPath = fullPath,
                    ReferenceAudioPath = referencePath,
                    ReferenceFileName = File.Exists(referencePath) ? Path.GetFileName(referencePath) : "",
                    RelativePath = Path.GetRelativePath(rootDirectory, fullPath),
                    FileName = Path.GetFileName(fullPath),
                    Language = language.ToUpperInvariant(),
                    PromptId = promptId,
                    ExpectedText = expectedText,
                    DurationText = analysis.Duration.ToString(@"mm\:ss"),
                    GeneratedDurationSeconds = analysis.Duration.TotalSeconds,
                    ReferenceDurationSeconds = referenceDurationSeconds,
                    ReferenceDurationText = referenceDurationSeconds > 0
                        ? TimeSpan.FromSeconds(referenceDurationSeconds).ToString(@"mm\:ss")
                        : "",
                    TotalDurationRatioText = referenceDurationSeconds > 0
                        ? $"{analysis.Duration.TotalSeconds / referenceDurationSeconds:F2}×"
                        : "—",
                    FormatText = $"{analysis.SampleRate.ToString(CultureInfo.InvariantCulture)} Hz / {analysis.BitsPerSample}-bit / {analysis.Channels} ch",
                    PeakText = $"{analysis.PeakDbfs:F1} dBFS",
                    RmsText = $"{analysis.RmsDbfs:F1} dBFS",
                    ClippingText = $"{analysis.ClippedSamplePercent:F4}%",
                    QuietSamplesText = $"{analysis.EstimatedSilencePercent:F1}%",
                    DcOffsetText = analysis.DcOffset.ToString("F5", CultureInfo.InvariantCulture),
                    Status = status,
                    Issues = issues.Count == 0 ? (status == "FAIL" ? "No usable audio signal detected." : "No basic signal warnings.") : string.Join("; ", issues)
                });
            }
            catch (Exception ex)
            {
                results.Add(new GeneratedAudioQualityItem
                {
                    FullPath = fullPath,
                    ReferenceAudioPath = referencePath,
                    ReferenceFileName = File.Exists(referencePath) ? Path.GetFileName(referencePath) : "",
                    RelativePath = Path.GetRelativePath(rootDirectory, fullPath),
                    FileName = Path.GetFileName(fullPath),
                    Language = language.ToUpperInvariant(),
                    PromptId = promptId,
                    ExpectedText = expectedText,
                    ReferenceDurationSeconds = referenceDurationSeconds,
                    ReferenceDurationText = referenceDurationSeconds > 0
                        ? TimeSpan.FromSeconds(referenceDurationSeconds).ToString(@"mm\:ss")
                        : "",
                    Status = "FAIL",
                    Issues = "Could not read WAV: " + ex.Message
                });
            }
        }

        return results;
    }

    public static string BuildCsv(IEnumerable<GeneratedAudioQualityItem> items)
    {
        var builder = new StringBuilder();
        builder.AppendLine("Status,Language,PromptId,File,ReferenceFile,GeneratedDuration,ReferenceDurationSeconds,TotalDurationRatio,Format,PeakDbfs,RmsDbfs,ClippingPercent,QuietSamplesPercent,DcOffset,Issues,ExpectedText,RelativePath");
        foreach (var item in items)
        {
            var fields = new[]
            {
                item.Status, item.Language, item.PromptId, item.FileName, item.ReferenceFileName, item.DurationText,
                item.ReferenceDurationSeconds.ToString("F2", CultureInfo.InvariantCulture), item.TotalDurationRatioText,
                item.FormatText, item.PeakText, item.RmsText, item.ClippingText,
                item.QuietSamplesText, item.DcOffsetText, item.Issues, item.ExpectedText, item.RelativePath
            };
            builder.AppendLine(string.Join(",", fields.Select(EscapeCsv)));
        }
        return builder.ToString();
    }

    private static string EscapeCsv(string value) =>
        "\"" + (value ?? "").Replace("\"", "\"\"") + "\"";

    private static List<string> Evaluate(AudioAnalysisResult analysis)
    {
        var issues = new List<string>();

        if (analysis.Duration < TimeSpan.FromMilliseconds(500))
            issues.Add("Output is unusually short");
        else if (analysis.Duration > TimeSpan.FromSeconds(90))
            issues.Add("Output is unusually long");

        if (analysis.SampleRate < 16000)
            issues.Add("Sample rate is below 16 kHz");

        if (analysis.Channels is < 1 or > 2)
            issues.Add("Unusual channel count");

        if (analysis.ClippedSamplePercent > 0.001)
            issues.Add("Clipping-like peaks detected");
        else if (analysis.PeakDbfs > -0.05)
            issues.Add("Peak is extremely close to digital full scale");

        if (analysis.RmsDbfs < -45)
            issues.Add("Average signal level is very low");
        else if (analysis.RmsDbfs > -4)
            issues.Add("Average signal level is unusually high");

        if (analysis.EstimatedSilencePercent > 99)
            issues.Add("Almost all samples are below -50 dBFS");

        if (Math.Abs(analysis.DcOffset) > 0.02)
            issues.Add("Possible DC offset");

        return issues;
    }

    private static (string Language, string PromptId) IdentifyBatchItem(string fullPath)
    {
        for (var directory = new DirectoryInfo(Path.GetDirectoryName(fullPath)!);
             directory is not null;
             directory = directory.Parent)
        {
            if (!directory.Name.StartsWith("Batch-", StringComparison.OrdinalIgnoreCase))
                continue;

            var parts = directory.Name.Split('-', 3, StringSplitOptions.RemoveEmptyEntries);
            var language = parts.Length >= 2 && (parts[1] == "en" || parts[1] == "hu") ? parts[1] : "";
            return (language, Path.GetFileNameWithoutExtension(fullPath));
        }

        var fileName = Path.GetFileName(fullPath);
        if (fileName.StartsWith("MOSS-en-", StringComparison.OrdinalIgnoreCase)) return ("en", "—");
        if (fileName.StartsWith("MOSS-hu-", StringComparison.OrdinalIgnoreCase)) return ("hu", "—");
        return ("", "—");
    }
}
