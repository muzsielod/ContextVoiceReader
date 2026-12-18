using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;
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
    private string _activeLanguage = "en";
    private RecordingPrompt? _activePrompt;
    private string _activeRecordingPath = "";

    public MainWindow()
    {
        InitializeComponent();
        // Keep the active prompt set synchronized with the visible language selection.
        LanguageBox.SelectionChanged += LanguageBox_SelectionChanged;
        DataPathText.Text = _manifest.RootDirectory;
        _recorder.LevelChanged += (_, args) =>
            Dispatcher.Invoke(() => LevelText.Text = $"Input level: {args.Rms:P0}");
        _recorder.RecordingStopped += OnRecordingStopped;
        LoadPrompts();
    }

    private void LoadPrompts_Click(object sender, RoutedEventArgs e) => LoadPrompts();

    private void LanguageBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded || _recorder.IsRecording) return;
        LoadPrompts();
    }

    private void LoadPrompts()
    {
        _language = (LanguageBox.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "en";
        _prompts = PromptLibrary.Load(_language);
        _promptIndex = 0;
        ShowPrompt();
        NextPromptButton.IsEnabled = _prompts.Count > 1;
        StatusText.Text = $"Loaded {_prompts.Count} {_language} pilot prompts.";
    }

    private void ShowPrompt()
    {
        if (_prompts.Count == 0) return;
        var prompt = _prompts[_promptIndex];
        PromptCounter.Text = $"Prompt {_promptIndex + 1} / {_prompts.Count}";
        PromptCategory.Text = prompt.Category;
        PromptText.Text = prompt.Text;
    }

    private void NextPrompt_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder.IsRecording || _prompts.Count == 0) return;

        if (_promptIndex >= _prompts.Count - 1)
        {
            NextPromptButton.IsEnabled = false;
            StatusText.Text = $"Completed all {_prompts.Count} {_language} prompts. Select the other language and click Load prompts to continue.";
            return;
        }

        _promptIndex++;
        ShowPrompt();
    }

    private async void Record_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder.IsRecording || _prompts.Count == 0) return;
        try
        {
            _activePrompt = _prompts[_promptIndex];
            _activeLanguage = _language;
            _activeRecordingPath = _manifest.CreateRecordingPath(_activeLanguage, _activePrompt.Id);
            RecordButton.IsEnabled = false;
            LanguageBox.IsEnabled = false;
            NextPromptButton.IsEnabled = false;
            StatusText.Text = "Recording… speak naturally.";
            await _recorder.StartAsync(_activeRecordingPath);
            StopButton.IsEnabled = true;
        }
        catch (Exception ex)
        {
            RecordButton.IsEnabled = true;
            LanguageBox.IsEnabled = true;
            NextPromptButton.IsEnabled = true;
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
        await Dispatcher.InvokeAsync(() =>
        {
            RecordButton.IsEnabled = true;
            StopButton.IsEnabled = false;
            LanguageBox.IsEnabled = true;
            NextPromptButton.IsEnabled = true;
        });

        if (e.Error is not null)
        {
            await Dispatcher.InvokeAsync(() => StatusText.Text = $"Recording error: {e.Error.Message}");
            return;
        }

        try
        {
            var prompt = _activePrompt ?? throw new InvalidOperationException("The active prompt was not retained.");
            var analysis = await WaveFileAnalyzer.AnalyzeAsync(_activeRecordingPath);
            await _manifest.AddRecordingAsync(new RecordingEntry
            {
                Id = Guid.NewGuid().ToString("N"),
                PromptId = prompt.Id,
                Language = _activeLanguage,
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

            await Dispatcher.InvokeAsync(() => StatusText.Text =
                $"Saved. {analysis.Duration.ToString("mm\\:ss")} • peak {analysis.PeakDbfs:F1} dBFS • clipping {analysis.ClippedSamplePercent:F3}% • silence estimate {analysis.EstimatedSilencePercent:F1}%.");
        }
        catch (Exception ex)
        {
            await Dispatcher.InvokeAsync(() => StatusText.Text =
                $"WAV saved, but analysis or manifest update failed: {ex.Message}");
        }
    }


    private async void ImportPhoneRecording_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder.IsRecording || _prompts.Count == 0) return;

        var dialog = new OpenFileDialog
        {
            Title = "Import a phone recording",
            Filter = "WAV audio (*.wav)|*.wav",
            CheckFileExists = true,
            Multiselect = false
        };
        if (dialog.ShowDialog(this) != true) return;

        try
        {
            var prompt = _prompts[_promptIndex];
            var extension = Path.GetExtension(dialog.FileName);
            var destination = _manifest.CreateImportedRecordingPath(_language, prompt.Id, extension);
            File.Copy(dialog.FileName, destination, false);

            var analysis = await WaveFileAnalyzer.AnalyzeAsync(destination);
            await _manifest.AddRecordingAsync(new RecordingEntry
            {
                Id = Guid.NewGuid().ToString("N"),
                PromptId = prompt.Id,
                Language = _language,
                Category = prompt.Category,
                RelativePath = Path.GetRelativePath(_manifest.RootDirectory, destination),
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

            var relativePath = Path.GetRelativePath(_manifest.RootDirectory, destination);
            StatusText.Text = $"Imported {_language.ToUpperInvariant()} prompt {_promptIndex + 1}/{_prompts.Count} ({prompt.Id}). Saved to {relativePath} • {analysis.Duration.ToString("mm\\:ss")} • {analysis.SampleRate} Hz • {analysis.BitsPerSample}-bit • peak {analysis.PeakDbfs:F1} dBFS.";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Phone WAV import failed: {ex.Message}";
        }
    }

    private async void RebuildManifest_Click(object sender, RoutedEventArgs e)
    {
        if (_recorder.IsRecording) return;

        var confirmation = MessageBox.Show(
            this,
            "This will scan the existing phone WAV files under imports\\en and imports\\hu. " +
            "It requires exactly one recognized WAV for every English and Hungarian prompt. " +
            "The current manifest will be backed up before it is replaced. Audio files will not be moved, renamed, or deleted.\n\nContinue?",
            "Rebuild dataset index",
            MessageBoxButton.YesNo,
            MessageBoxImage.Warning);

        if (confirmation != MessageBoxResult.Yes) return;

        RebuildManifestButton.IsEnabled = false;
        LanguageBox.IsEnabled = false;
        LoadPromptsButton.IsEnabled = false;
        RecordButton.IsEnabled = false;
        NextPromptButton.IsEnabled = false;
        ImportPhoneButton.IsEnabled = false;
        StatusText.Text = "Checking the existing English and Hungarian WAV folders…";

        try
        {
            var result = await _manifest.RebuildImportedManifestAsync(
                PromptLibrary.Load("en"),
                PromptLibrary.Load("hu"));

            var backup = string.IsNullOrWhiteSpace(result.BackupFileName)
                ? "No previous manifest existed."
                : $"Previous manifest backup: {result.BackupFileName}";

            StatusText.Text =
                $"Dataset index rebuilt: English {result.EnglishCount}/22, Hungarian {result.HungarianCount}/25. {backup}";

            MessageBox.Show(
                this,
                $"The dataset index now contains {result.EnglishCount} English and {result.HungarianCount} Hungarian phone recordings.\n\n{backup}\n\nNo audio files were changed.",
                "Dataset index rebuilt",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Manifest was not changed: {ex.Message}";
            MessageBox.Show(
                this,
                $"The manifest was left unchanged.\n\n{ex.Message}",
                "Dataset validation failed",
                MessageBoxButton.OK,
                MessageBoxImage.Warning);
        }
        finally
        {
            RebuildManifestButton.IsEnabled = true;
            LanguageBox.IsEnabled = true;
            LoadPromptsButton.IsEnabled = true;
            RecordButton.IsEnabled = true;
            NextPromptButton.IsEnabled = _prompts.Count > 1 && _promptIndex < _prompts.Count - 1;
            ImportPhoneButton.IsEnabled = true;
        }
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
