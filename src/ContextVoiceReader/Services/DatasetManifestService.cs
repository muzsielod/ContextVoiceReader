using System.IO;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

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
}
