namespace ContextVoiceReader.Models;

public sealed class DatasetReviewRow
{
    public required RecordingEntry Entry { get; init; }
    public string Language { get; init; } = "";
    public string PromptId { get; init; } = "";
    public string Category { get; init; } = "";
    public string PromptText { get; init; } = "";
    public string AudioPath { get; init; } = "";
    public string DurationText { get; init; } = "";
    public string SampleRateText { get; init; } = "";
    public string ReviewStatus { get; set; } = "needs-human-review";
    public bool CanPlay => !string.IsNullOrWhiteSpace(AudioPath) && File.Exists(AudioPath);
}
