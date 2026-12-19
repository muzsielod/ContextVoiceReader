using System.IO;
using System.Windows;

using ContextVoiceReader.Models;

namespace ContextVoiceReader;

public partial class MainWindow
{
    private bool _playGeneratedAfterOriginal;
    private bool _isPlayingGenerated;
    private string _pendingComparisonPlaybackStatus = "";

    private void GeneratedAudioQualityGrid_SelectionChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        StopAudioComparisonPlayback(updateStatus: false);
        UpdateAudioComparisonSelection();
    }

    private void UpdateAudioComparisonSelection()
    {
        var item = GeneratedAudioQualityGrid.SelectedItem as GeneratedAudioQualityItem;
        if (item is null)
        {
            AudioComparePromptText.Text = "Select a generated batch row above.";
            AudioCompareOriginalDurationText.Text = "Duration: —";
            AudioCompareGeneratedDurationText.Text = "Duration: —";
            AudioCompareDurationRatioText.Text = "—";
            PlayOriginalAudioButton.IsEnabled = false;
            PlayGeneratedAudioCompareButton.IsEnabled = false;
            PlayAudioComparisonButton.IsEnabled = false;
            StopAudioComparisonButton.IsEnabled = false;
            return;
        }

        AudioComparePromptText.Text = string.IsNullOrWhiteSpace(item.ExpectedText)
            ? $"{item.Language} / {item.PromptId} — no prompt text is available for this file."
            : item.ExpectedText;

        var hasGenerated = File.Exists(item.FullPath);
        var hasOriginal = !string.IsNullOrWhiteSpace(item.ReferenceAudioPath) &&
                          File.Exists(item.ReferenceAudioPath);

        AudioCompareOriginalDurationText.Text = hasOriginal
            ? $"Duration: {FormatAudioDuration(item.ReferenceDurationSeconds)}"
            : "Duration: no matching source WAV";
        AudioCompareGeneratedDurationText.Text = hasGenerated
            ? $"Duration: {FormatAudioDuration(item.GeneratedDurationSeconds)}"
            : "Duration: generated WAV not found";

        if (hasOriginal && hasGenerated && item.ReferenceDurationSeconds > 0 &&
            item.GeneratedDurationSeconds > 0)
        {
            var ratio = item.GeneratedDurationSeconds / item.ReferenceDurationSeconds;
            var differencePercent = (ratio - 1.0) * 100.0;
            var differenceText = Math.Abs(differencePercent) < 0.5
                ? "about the same total duration"
                : $"{differencePercent:+0.0;-0.0;0.0}%";
            AudioCompareDurationRatioText.Text =
                $"{ratio:F2}× original duration ({differenceText}).";
        }
        else
        {
            AudioCompareDurationRatioText.Text =
                hasOriginal && hasGenerated
                    ? "Duration comparison unavailable in the dataset index."
                    : "A matched original and generated WAV are required.";
        }

        PlayOriginalAudioButton.IsEnabled = hasOriginal;
        PlayGeneratedAudioCompareButton.IsEnabled = hasGenerated;
        PlayAudioComparisonButton.IsEnabled = hasOriginal && hasGenerated;
        StopAudioComparisonButton.IsEnabled = false;
    }

    private static string FormatAudioDuration(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds <= 0)
            return "—";

        var duration = TimeSpan.FromSeconds(seconds);
        return duration.TotalHours >= 1
            ? duration.ToString(@"h\:mm\:ss\.f")
            : duration.ToString(@"m\:ss\.f");
    }

    private void PlayOriginalAudio_Click(object sender, RoutedEventArgs e)
    {
        if (GeneratedAudioQualityGrid.SelectedItem is not GeneratedAudioQualityItem item ||
            string.IsNullOrWhiteSpace(item.ReferenceAudioPath) ||
            !File.Exists(item.ReferenceAudioPath))
            return;

        _playGeneratedAfterOriginal = false;
        _isPlayingGenerated = false;
        StartComparisonMedia(item.ReferenceAudioPath, "Playing original recording (A) at normal speed…");
    }

    private void PlayGeneratedAudioCompare_Click(object sender, RoutedEventArgs e)
    {
        if (GeneratedAudioQualityGrid.SelectedItem is not GeneratedAudioQualityItem item ||
            !File.Exists(item.FullPath))
            return;

        _playGeneratedAfterOriginal = false;
        _isPlayingGenerated = true;
        StartComparisonMedia(item.FullPath, "Playing generated speech (B) at normal speed…");
    }

    private void PlayAudioComparison_Click(object sender, RoutedEventArgs e)
    {
        if (GeneratedAudioQualityGrid.SelectedItem is not GeneratedAudioQualityItem item ||
            string.IsNullOrWhiteSpace(item.ReferenceAudioPath) ||
            !File.Exists(item.ReferenceAudioPath) ||
            !File.Exists(item.FullPath))
            return;

        _playGeneratedAfterOriginal = true;
        _isPlayingGenerated = false;
        StartComparisonMedia(item.ReferenceAudioPath, "Playing original recording (A) at normal speed…");
    }

    private void StartComparisonMedia(string path, string status)
    {
        if (!File.Exists(path))
        {
            AudioCompareStatusText.Text = "Audio file not found: " + path;
            StopAudioComparisonButton.IsEnabled = false;
            return;
        }

        try
        {
            AudioComparePlayer.Stop();
            AudioComparePlayer.Source = null;
            _pendingComparisonPlaybackStatus = status;
            AudioCompareStatusText.Text = "Opening local audio…";
            StopAudioComparisonButton.IsEnabled = true;
            AudioComparePlayer.Source = new Uri(Path.GetFullPath(path), UriKind.Absolute);
        }
        catch (Exception ex)
        {
            _playGeneratedAfterOriginal = false;
            _isPlayingGenerated = false;
            StopAudioComparisonButton.IsEnabled = false;
            AudioCompareStatusText.Text = "Could not open audio: " + ex.Message;
        }
    }

    private void AudioComparePlayer_MediaOpened(object sender, RoutedEventArgs e)
    {
        AudioComparePlayer.Play();
        AudioCompareStatusText.Text = _pendingComparisonPlaybackStatus;
        StopAudioComparisonButton.IsEnabled = true;
    }

    private void AudioComparePlayer_MediaEnded(object sender, RoutedEventArgs e)
    {
        if (_playGeneratedAfterOriginal && !_isPlayingGenerated &&
            GeneratedAudioQualityGrid.SelectedItem is GeneratedAudioQualityItem item &&
            File.Exists(item.FullPath))
        {
            _isPlayingGenerated = true;
            StartComparisonMedia(item.FullPath, "Original finished; now playing generated speech (B) at normal speed…");
            return;
        }

        _playGeneratedAfterOriginal = false;
        _isPlayingGenerated = false;
        StopAudioComparisonButton.IsEnabled = false;
        AudioCompareStatusText.Text = "Playback finished.";
    }

    private void AudioComparePlayer_MediaFailed(object sender, ExceptionRoutedEventArgs e)
    {
        _playGeneratedAfterOriginal = false;
        _isPlayingGenerated = false;
        StopAudioComparisonButton.IsEnabled = false;
        AudioCompareStatusText.Text = "Audio playback failed: " +
            (e.ErrorException?.Message ?? "Windows could not open this WAV file.");
    }

    private void StopAudioComparison_Click(object sender, RoutedEventArgs e) =>
        StopAudioComparisonPlayback();

    private void StopAudioComparisonPlayback(bool updateStatus = true)
    {
        _playGeneratedAfterOriginal = false;
        _isPlayingGenerated = false;
        _pendingComparisonPlaybackStatus = "";

        try
        {
            AudioComparePlayer.Stop();
            AudioComparePlayer.Source = null;
        }
        catch
        {
            // The media element may already be closing as the window shuts down.
        }

        StopAudioComparisonButton.IsEnabled = false;
        if (updateStatus)
            AudioCompareStatusText.Text = "Playback stopped.";
    }
}
