namespace ContextVoiceReader.Models;

public sealed class SpeechRecognitionResult
{
    public string PromptId { get; init; } = "";
    public string Language { get; init; } = "";
    public string ReferenceFileName { get; init; } = "";
    public string GeneratedFileName { get; init; } = "";
    public string ExpectedText { get; init; } = "";

    public string ReferenceWerText { get; init; } = "—";
    public string GeneratedWerText { get; init; } = "—";
    public string WerDeltaText { get; init; } = "—";
    public string ReferenceCerText { get; init; } = "—";
    public string GeneratedCerText { get; init; } = "—";

    public string ReferenceTranscript { get; init; } = "";
    public string GeneratedTranscript { get; init; } = "";
    public string ReferenceDetectedLanguage { get; init; } = "";
    public string GeneratedDetectedLanguage { get; init; } = "";
    public string ReferenceLanguageProbabilityText { get; init; } = "";
    public string GeneratedLanguageProbabilityText { get; init; } = "";
    public string ReferenceAverageLogProbabilityText { get; init; } = "";
    public string GeneratedAverageLogProbabilityText { get; init; } = "";
    public string ReferenceError { get; init; } = "";
    public string GeneratedError { get; init; } = "";

    public string ComparisonNote { get; init; } = "";
}
