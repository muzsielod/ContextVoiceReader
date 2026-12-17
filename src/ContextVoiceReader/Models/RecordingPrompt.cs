namespace ContextVoiceReader.Models;

public sealed class RecordingPrompt
{
    public required string Id { get; init; }
    public required string Category { get; init; }
    public required string Text { get; init; }
}
