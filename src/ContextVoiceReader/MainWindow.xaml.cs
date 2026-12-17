using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using ContextVoiceReader.Models;
using ContextVoiceReader.Services;

namespace ContextVoiceReader;

public partial class MainWindow : Window
{
    private readonly AudioRecordingService _recorder = new();
    private readonly DatasetManifestService _manifest = new();
    private List<RecordingPrompt> _prompts = [];
    private int _promptIndex;
    private string _language = "en";
    private string _activeRecordingPath = "";

    public MainWindow()
    {
        InitializeComponent();
        DataPathText.Text = _manifest.RootDirectory;
        _recorder.LevelChanged += (_, level) => Dispatcher.Invoke(() => LevelText.Text = $"Input level: {level:P0}");
        _recorder.RecordingStopped += OnRecordingStopped;
        LoadPrompts();
    }

    private void LoadPrompts_Click(object sender, RoutedEventArgs e) => LoadPrompts();

    private void LoadPrompts()
    {
        _language = (LanguageBox.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "en";
        _prompts = PromptLibrary.Load(_language);
        _promptIndex = 0;
        ShowPrompt();
        StatusText.Text = $"Loaded {_prompts.Count} {_language} pilot prompts.";
    }

    private void ShowPrompt()
    {
        if (_prompts.Count == 0) return;
        var p = _prompts[_promptIndex];
        PromptCounter.Text = $"Prompt {_promptIndex + 1} / {_prompts.Count}";
        PromptCategory.Text = p.Category;
        PromptText.Text = p.Text;
    }

    private void NextPrompt_Click(object sender, RoutedEventArgs e)
    {
        if (_prompts.Count == 0) return;
        _promptIndex = (_promptIndex + 1) % _prompts.Count;
        ShowPrompt();
    }

    private async void Record_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder.IsRecording || _prompts.Count == 0) return;
        try
        {
            var p = _prompts[_promptIndex];
            _activeRecordingPath = _manifest.CreateRecordingPath(_language, p.Id);
            RecordButton.IsEnabled = false;
            LanguageBox.IsEnabled = false;
            StatusText.Text = "Recording… speak naturally.";
            await _recorder.StartAsync(_activeRecordingPath);
            StopButton.IsEnabled = true;
        }
        catch (Exception ex)
        {
            RecordButton.IsEnabled = true;
            LanguageBox.IsEnabled = true;
            StatusText.Text = $"Could not start recording: {ex.Message}";
        }
    }

    private async void Stop_Click(object sender, RoutedEventArgs e)
    {
        StopButton.IsEnabled = false;
        await _recorder.StopAsync();
    }

    private async void OnRecordingStopped(object? sender, RecordingStoppedEventArgs e)
    {
        await Dispatcher.InvokeAsync(async () =>
        {
            RecordButton.IsEnabled = true;
            StopButton.IsEnabled = false;
            LanguageBox.IsEnabled = true;
            if (e.Error is not null)
            {
                StatusText.Text = $"Recording error: {e.Error.Message}";
                return;
            }

            try
            {
                var analysis = await WaveFileAnalyzer.AnalyzeAsync(_activeRecordingPath);
                var prompt = _prompts[_promptIndex];
                await _manifest.AddRecordingAsync(new RecordingEntry
                {
                    Id = Guid.NewGuid().ToString("N"),
                    PromptId = prompt.Id,
                    Language = _language,
                    Category = prompt.Category,
                    RelativePath = Path.GetRelativePath(_manifest.RootDirectory, _activeRecordingPath),
                    RecordedAtUtc = DateTime.UtcNow,
                    DurationSeconds = analysis.Duration.TotalSeconds,
                    SampleRate = analysis.SampleRate,
                    Channels = analysis.Channels,
                    BitsPerSample = analysis.BitsPerSample,
                    PeakDbfs = analysis.PeakDbfs,
                    ClippedSamplePercent = analysis.ClippedSamplePercent,
                    EstimatedSilencePercent = analysis.EstimatedSilencePercent,
                    ReviewStatus = "needs-human-review"
                });
                StatusText.Text = $"Saved. {analysis.Duration:mm\:ss} • peak {analysis.PeakDbfs:F1} dBFS • clipping {analysis.ClippedSamplePercent:F3}% • silence estimate {analysis.EstimatedSilencePercent:F1}%.";
            }
            catch (Exception ex)
            {
                StatusText.Text = $"Saved WAV, but analysis/manifest update failed: {ex.Message}";
            }
        });
    }

    private void OpenDataFolder_Click(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(_manifest.RootDirectory);
        Process.Start(new ProcessStartInfo("explorer.exe", _manifest.RootDirectory) { UseShellExecute = true });
    }

    protected override async void OnClosed(EventArgs e)
    {
        if (_recorder.IsRecording) await _recorder.StopAsync();
        _recorder.Dispose();
        base.OnClosed(e);
    }
}
