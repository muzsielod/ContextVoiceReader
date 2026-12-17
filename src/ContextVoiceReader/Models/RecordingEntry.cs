namespace ContextVoiceReader.Models;

public sealed class RecordingEntry
{
    public required string Id { get; init; }
    public required string PromptId { get; init; }
    public required string Language { get; init; }
    public required string Category { get; init; }
    public required string RelativePath { get; init; }
    public DateTime RecordedAtUtc { get; init; }
    public double DurationSeconds { get; init; }
    public int SampleRate { get; init; }
    public int Channels { get; init; }
    public int BitsPerSample { get; init; }
    public double PeakDbfs { get; init; }
    public double ClippedSamplePercent { get; init; }
    public double EstimatedSilencePercent { get; init; }
    public string ReviewStatus { get; init; } = "needs-human-review";
}
