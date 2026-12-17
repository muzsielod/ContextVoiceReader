using System.IO;
using System.Text.Json;
using ContextVoiceReader.Models;

namespace ContextVoiceReader.Services;

public static class PromptLibrary
{
    public static List<RecordingPrompt> Load(string language)
    {
        var file = Path.Combine(AppContext.BaseDirectory, "Assets", "Scripts", $"{language}.json");
        if (!File.Exists(file)) return [];
        return JsonSerializer.Deserialize<List<RecordingPrompt>>(File.ReadAllText(file),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true }) ?? [];
    }
}
