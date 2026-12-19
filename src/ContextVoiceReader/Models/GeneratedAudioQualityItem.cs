namespace ContextVoiceReader.Models;

public sealed class GeneratedAudioQualityItem
{
    public string FullPath { get; init; } = "";
    public string ReferenceAudioPath { get; init; } = "";
    public string ReferenceFileName { get; init; } = "";
    public string RelativePath { get; init; } = "";
    public string FileName { get; init; } = "";
    public string Language { get; init; } = "—";
    public string PromptId { get; init; } = "—";
    public string ExpectedText { get; init; } = "";
    public string DurationText { get; init; } = "";
    public double GeneratedDurationSeconds { get; init; }
    public double ReferenceDurationSeconds { get; init; }
    public string ReferenceDurationText { get; init; } = "";
    public string TotalDurationRatioText { get; init; } = "";
    public string FormatText { get; init; } = "";
    public string PeakText { get; init; } = "";
    public string RmsText { get; init; } = "";
    public string ClippingText { get; init; } = "";
    public string QuietSamplesText { get; init; } = "";
    public string DcOffsetText { get; init; } = "";
    public string Status { get; init; } = "";
    public string Issues { get; init; } = "";
}
