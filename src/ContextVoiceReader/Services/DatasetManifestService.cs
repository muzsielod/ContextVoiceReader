using System.IO;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public sealed record DatasetReconciliationResult(
    int EnglishCount,
    int HungarianCount,
    string BackupFileName);

public sealed class DatasetManifestService
{
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };
    public string RootDirectory { get; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "ContextVoiceReader", "VoiceData");

    private string ManifestPath => Path.Combine(RootDirectory, "manifest.json");

    public string CreateRecordingPath(string language, string promptId)
    {
        var folder = Path.Combine(RootDirectory, "recordings", language, DateTime.UtcNow.ToString("yyyy-MM"));
        Directory.CreateDirectory(folder);
        return Path.Combine(folder, $"{DateTime.UtcNow:yyyyMMdd-HHmmss}_{promptId}.wav");
    }

    public string CreateImportedRecordingPath(string language, string promptId, string extension)
    {
        var safeExtension = extension.ToLowerInvariant();
        if (safeExtension != ".wav")
            throw new NotSupportedException("The initial phone-import workflow accepts WAV files only.");
        var folder = Path.Combine(RootDirectory, "imports", language, DateTime.UtcNow.ToString("yyyy-MM"));
        Directory.CreateDirectory(folder);
        return Path.Combine(folder, $"{DateTime.UtcNow:yyyyMMdd-HHmmss}_{promptId}_original{safeExtension}");
    }

    public string? FindPreferredReferenceAudio(string language)
    {
        if (language is not ("en" or "hu"))
            throw new ArgumentException("Only English and Hungarian reference recordings are supported.", nameof(language));

        var searchRoots = new[]
        {
            Path.Combine(RootDirectory, "imports", language),
            Path.Combine(RootDirectory, "recordings", language)
        };

        var files = searchRoots
            .Where(Directory.Exists)
            .SelectMany(root => Directory.EnumerateFiles(root, "*.wav", SearchOption.AllDirectories))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (files.Length == 0)
            return null;

        var naturalCandidates = files
            .Select(path =>
            {
                var stem = Path.GetFileNameWithoutExtension(path);
                var marker = stem.LastIndexOf($"_{language}-natural-", StringComparison.OrdinalIgnoreCase);
                if (marker < 0)
                    return (Path: path, PromptId: (string?)null);

                var promptId = stem[(marker + 1)..].Split('_')[0];
                return (Path: path, PromptId: promptId);
            })
            .Where(x => x.PromptId is not null)
            .OrderBy(x => x.PromptId, StringComparer.OrdinalIgnoreCase)
            .ThenByDescending(x => File.GetLastWriteTimeUtc(x.Path))
            .ToArray();

        // Natural-01 is the preferred reference. If it is unavailable, choose
        // the first available natural-speaking take for that language.
        var preferred = naturalCandidates.FirstOrDefault(x =>
            string.Equals(x.PromptId, $"{language}-natural-01", StringComparison.OrdinalIgnoreCase));

        var selected = preferred.Path ?? naturalCandidates.FirstOrDefault().Path;
        return string.IsNullOrWhiteSpace(selected) ? null : Path.GetFullPath(selected);
    }

    public async Task<List<RecordingEntry>> LoadRecordingsAsync(string language)
    {
        if (language is not ("en" or "hu"))
            throw new ArgumentException("Only English and Hungarian recordings are supported.", nameof(language));
        if (!File.Exists(ManifestPath)) return [];

        await using var input = File.OpenRead(ManifestPath);
        var entries = await JsonSerializer.DeserializeAsync<List<RecordingEntry>>(input) ?? [];
        return entries.Where(x => string.Equals(x.Language, language, StringComparison.OrdinalIgnoreCase))
            .OrderBy(x => x.PromptId, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public async Task AddRecordingAsync(RecordingEntry entry)
    {
        Directory.CreateDirectory(RootDirectory);
        List<RecordingEntry> entries = [];
        if (File.Exists(ManifestPath))
        {
            await using var input = File.OpenRead(ManifestPath);
            entries = await JsonSerializer.DeserializeAsync<List<RecordingEntry>>(input) ?? [];
        }
        entries.Add(entry);
        var temp = ManifestPath + ".tmp";
        await using (var output = File.Create(temp))
            await JsonSerializer.SerializeAsync(output, entries, JsonOptions);
        File.Move(temp, ManifestPath, true);
    }

    public async Task SetReviewStatusAsync(string recordingId, string reviewStatus)
    {
        if (string.IsNullOrWhiteSpace(recordingId))
            throw new ArgumentException("A recording ID is required.", nameof(recordingId));

        var normalizedStatus = reviewStatus?.Trim().ToLowerInvariant();
        if (normalizedStatus is not ("approved" or "needs-human-review" or "rejected"))
            throw new ArgumentOutOfRangeException(
                nameof(reviewStatus),
                "Review status must be approved, needs-human-review or rejected.");

        if (!File.Exists(ManifestPath))
            throw new FileNotFoundException("The local voice manifest was not found.", ManifestPath);

        await using var input = File.OpenRead(ManifestPath);
        var entries = await JsonSerializer.DeserializeAsync<List<RecordingEntry>>(input) ?? [];
        var entry = entries.FirstOrDefault(x =>
            string.Equals(x.Id, recordingId, StringComparison.OrdinalIgnoreCase));
        if (entry is null)
            throw new InvalidOperationException("The selected recording is no longer present in the manifest.");

        entry.ReviewStatus = normalizedStatus;

        var temp = ManifestPath + ".review.tmp";
        try
        {
            await using (var output = File.Create(temp))
                await JsonSerializer.SerializeAsync(output, entries, JsonOptions);
            File.Move(temp, ManifestPath, true);
        }
        catch
        {
            if (File.Exists(temp))
                File.Delete(temp);
            throw;
        }
    }

    public async Task<DatasetReconciliationResult> RebuildImportedManifestAsync(
        IReadOnlyCollection<RecordingPrompt> englishPrompts,
        IReadOnlyCollection<RecordingPrompt> hungarianPrompts)
    {
        Directory.CreateDirectory(RootDirectory);

        List<RecordingEntry> existingEntries = [];
        if (File.Exists(ManifestPath))
        {
            await using var input = File.OpenRead(ManifestPath);
            existingEntries = await JsonSerializer.DeserializeAsync<List<RecordingEntry>>(input) ?? [];
        }

        var existingByPath = new Dictionary<string, RecordingEntry>(StringComparer.OrdinalIgnoreCase);
        foreach (var entry in existingEntries.OrderByDescending(x => x.RecordedAtUtc))
        {
            var fullPath = Path.GetFullPath(Path.Combine(RootDirectory, entry.RelativePath));
            existingByPath.TryAdd(fullPath, entry);
        }

        var rebuilt = new List<RecordingEntry>();
        var problems = new List<string>();

        await AddLanguageAsync("en", englishPrompts);
        await AddLanguageAsync("hu", hungarianPrompts);

        if (problems.Count > 0)
        {
            throw new InvalidOperationException(
                "The manifest was not changed because the imported WAV folders do not contain exactly one file for every prompt.\n\n" +
                string.Join("\n", problems));
        }

        var backupFileName = "";
        if (File.Exists(ManifestPath))
        {
            backupFileName = $"manifest.backup-{DateTime.UtcNow:yyyyMMdd-HHmmss-fff}.json";
            File.Copy(ManifestPath, Path.Combine(RootDirectory, backupFileName), false);
        }

        var tempPath = ManifestPath + ".rebuild.tmp";
        try
        {
            await using (var output = File.Create(tempPath))
                await JsonSerializer.SerializeAsync(output, rebuilt, JsonOptions);
            File.Move(tempPath, ManifestPath, true);
        }
        catch
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            throw;
        }

        return new DatasetReconciliationResult(
            rebuilt.Count(x => x.Language == "en"),
            rebuilt.Count(x => x.Language == "hu"),
            backupFileName);

        async Task AddLanguageAsync(string language, IReadOnlyCollection<RecordingPrompt> prompts)
        {
            var folder = Path.Combine(RootDirectory, "imports", language);
            var files = Directory.Exists(folder)
                ? Directory.EnumerateFiles(folder, "*.wav", SearchOption.AllDirectories)
                    .OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToArray()
                : Array.Empty<string>();

            var filesByPrompt = prompts.ToDictionary(x => x.Id, _ => new List<string>(), StringComparer.OrdinalIgnoreCase);
            var unknownFiles = new List<string>();

            foreach (var file in files)
            {
                var stem = Path.GetFileNameWithoutExtension(file);
                var prompt = prompts
                    .Where(x => stem.EndsWith($"_{x.Id}_original", StringComparison.OrdinalIgnoreCase))
                    .OrderByDescending(x => x.Id.Length)
                    .FirstOrDefault();

                if (prompt is null)
                {
                    unknownFiles.Add(Path.GetRelativePath(RootDirectory, file));
                    continue;
                }

                filesByPrompt[prompt.Id].Add(file);
            }

            var missing = filesByPrompt.Where(x => x.Value.Count == 0).Select(x => x.Key).ToArray();
            var duplicates = filesByPrompt.Where(x => x.Value.Count > 1)
                .Select(x => $"{x.Key} ({x.Value.Count} files)").ToArray();

            if (missing.Length > 0)
                problems.Add($"{language}: missing prompts: {string.Join(", ", missing)}");
            if (duplicates.Length > 0)
                problems.Add($"{language}: multiple files for prompts: {string.Join(", ", duplicates)}");
            if (unknownFiles.Count > 0)
                problems.Add($"{language}: filenames not recognized: {string.Join(", ", unknownFiles)}");

            if (missing.Length > 0 || duplicates.Length > 0 || unknownFiles.Count > 0)
                return;

            foreach (var prompt in prompts)
            {
                var file = filesByPrompt[prompt.Id][0];
                var analysis = await WaveFileAnalyzer.AnalyzeAsync(file);
                var relativePath = Path.GetRelativePath(RootDirectory, file);
                var fullPath = Path.GetFullPath(file);
                existingByPath.TryGetValue(fullPath, out var previous);

                rebuilt.Add(new RecordingEntry
                {
                    Id = previous?.Id ?? Guid.NewGuid().ToString("N"),
                    PromptId = prompt.Id,
                    Language = language,
                    Category = prompt.Category,
                    RelativePath = relativePath,
                    RecordedAtUtc = previous?.RecordedAtUtc ?? File.GetLastWriteTimeUtc(file),
                    DurationSeconds = analysis.Duration.TotalSeconds,
                    SampleRate = analysis.SampleRate,
                    Channels = analysis.Channels,
                    BitsPerSample = analysis.BitsPerSample,
                    PeakDbfs = analysis.PeakDbfs,
                    ClippedSamplePercent = analysis.ClippedSamplePercent,
                    EstimatedSilencePercent = analysis.EstimatedSilencePercent,
                    ReviewStatus = previous?.ReviewStatus ?? "needs-human-review"
                });
            }
        }
    }
}