using System.IO;
using System.Text.Json;

namespace ContextVoiceReader.Services;

public sealed class ModelSettingsService
{
    private readonly string _settingsPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "ContextVoiceReader", "Settings", "model-settings.json");

    private readonly Dictionary<string, string> _referenceAudioPaths;

    public ModelSettingsService()
    {
        _referenceAudioPaths = Load();
    }

    public string GetReferenceAudioPath(string language)
    {
        ValidateLanguage(language);
        return _referenceAudioPaths.TryGetValue(language, out var path) ? path : "";
    }

    public void SaveReferenceAudioPath(string language, string path)
    {
        ValidateLanguage(language);

        _referenceAudioPaths[language] = string.IsNullOrWhiteSpace(path)
            ? ""
            : Path.GetFullPath(path);

        var directory = Path.GetDirectoryName(_settingsPath)
            ?? throw new InvalidOperationException("The local settings directory could not be resolved.");
        Directory.CreateDirectory(directory);

        var temporaryPath = _settingsPath + ".tmp";
        try
        {
            File.WriteAllText(temporaryPath, JsonSerializer.Serialize(
                _referenceAudioPaths,
                new JsonSerializerOptions { WriteIndented = true }));
            File.Move(temporaryPath, _settingsPath, true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
                File.Delete(temporaryPath);
        }
    }

    private Dictionary<string, string> Load()
    {
        try
        {
            if (!File.Exists(_settingsPath))
                return new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

            var values = JsonSerializer.Deserialize<Dictionary<string, string>>(
                File.ReadAllText(_settingsPath));
            return values is null
                ? new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                : new Dictionary<string, string>(values, StringComparer.OrdinalIgnoreCase);
        }
        catch
        {
            // A damaged settings file must not prevent the application from starting.
            return new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        }
    }

    private static void ValidateLanguage(string language)
    {
        if (language is not ("en" or "hu"))
            throw new ArgumentException("Only English and Hungarian reference paths are supported.", nameof(language));
    }
}
