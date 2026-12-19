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
    private readonly LocalModelService _localModel = new();
    private readonly MossLocalV15Service _mossV15 = new();
    private readonly CompleteVoiceValidationService _completeVoiceValidation;
    private readonly ModelSettingsService _modelSettings = new();
    private List<RecordingPrompt> _prompts = [];
    private int _promptIndex;
    private string _language = "en";
    private string _activeLanguage = "en";
    private RecordingPrompt? _activePrompt;
    private const string EnglishSynthesisSample =
        "The old clock stopped just before midnight. Somewhere beyond the window, a door opened.";
    private const string HungarianSynthesisSample =
        "A régi óra éjfél előtt néhány perccel megállt. Odakint, az ablakon túl, lassan kinyílt egy ajtó.";

    private string _activeRecordingPath = "";
    private string _activeSynthesisLanguage = "en";
    private string _lastAutoSynthesisSample = EnglishSynthesisSample;
    private readonly System.Collections.ObjectModel.ObservableCollection<BatchRecordingItem> _batchItems = [];
    private bool _batchRunning;
    private string _batchLoadedLanguage = "";


    public MainWindow()
    {
        InitializeComponent();
        InitializeGeneratedAudioQuality();
        InitializeOfflineSpeechRecognition();
        _completeVoiceValidation = new CompleteVoiceValidationService(
            _manifest, _mossV15, _generatedAudioQuality, _offlineSpeechRecognition);
        InitializeCompleteVoiceValidation();
        InitializeVoiceTraining();
        // Keep the active prompt set synchronized with the visible language selection.
        LanguageBox.SelectionChanged += LanguageBox_SelectionChanged;
        SynthesisLanguageBox.SelectionChanged += SynthesisLanguageBox_SelectionChanged;
        _activeSynthesisLanguage = GetSelectedSynthesisLanguage();
        _lastAutoSynthesisSample = SynthesisTextBox.Text;
        LoadReferenceAudioForLanguage(_activeSynthesisLanguage);
        DataPathText.Text = _manifest.RootDirectory;
        LocalModelStatusText.Text = _localModel.GetStatusText();
        GenerateSpeechButton.IsEnabled = _localModel.IsPrepared;
        StartBatchButton.IsEnabled = _localModel.IsPrepared;
        PrepareLocalModelButton.IsEnabled = !_localModel.IsPrepared;
        PrepareLocalModelButton.Content = _localModel.IsPrepared ? "Model already prepared" : "Prepare local model";
        _recorder.LevelChanged += (_, args) =>
            Dispatcher.Invoke(() => LevelText.Text = $"Input level: {args.Rms:P0}");
        _recorder.RecordingStopped += OnRecordingStopped;
        LoadPrompts();
        BatchRecordingsGrid.ItemsSource = _batchItems;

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


    private void AppendModelLog(string line)
    {
        if (string.IsNullOrWhiteSpace(line)) return;

        _ = Dispatcher.BeginInvoke(new Action(() =>
        {
            LocalModelLogText.AppendText(line + Environment.NewLine);
            LocalModelLogText.ScrollToEnd();
        }));
    }

    private async void PrepareLocalModel_Click(object sender, RoutedEventArgs e)
    {
        PrepareLocalModelButton.IsEnabled = false;
        GenerateSpeechButton.IsEnabled = false;
        ModelSetupProgress.Visibility = Visibility.Visible;
        ModelSetupProgress.IsIndeterminate = true;
        LocalModelLogText.Clear();
        LocalModelStatusText.Text =
            "Preparing the local runtime and downloading public model files. Your voice recordings are not used or uploaded.";

        try
        {
            await _localModel.PrepareAsync(AppendModelLog);
            LocalModelStatusText.Text = _localModel.GetStatusText();
            GenerateSpeechButton.IsEnabled = _localModel.IsPrepared;
            StartBatchButton.IsEnabled = _localModel.IsPrepared;
            AppendModelLog("Setup verification completed.");
        }
        catch (Exception ex)
        {
            LocalModelStatusText.Text = "Local model setup failed. Your recordings were not changed.";
            AppendModelLog(ex.Message);
            MessageBox.Show(
                this,
                "The local model could not be prepared.\n\n" + ex.Message,
                "Local model setup failed",
                MessageBoxButton.OK,
                MessageBoxImage.Error);
        }
        finally
        {
            ModelSetupProgress.IsIndeterminate = false;
            ModelSetupProgress.Visibility = Visibility.Collapsed;
            PrepareLocalModelButton.IsEnabled = !_localModel.IsPrepared;
            PrepareLocalModelButton.Content = _localModel.IsPrepared
                ? "Model already prepared"
                : "Retry model setup";
        }
    }

    private string GetSelectedSynthesisLanguage() =>
        (SynthesisLanguageBox.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "en";

    private void SynthesisLanguageBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded) return;

        SaveCurrentReferenceAudio();
        _activeSynthesisLanguage = GetSelectedSynthesisLanguage();
        LoadReferenceAudioForLanguage(_activeSynthesisLanguage);

        // Update only the untouched built-in sample. Never overwrite text the user
        // has edited or pasted; the model speaks the language of the actual text.
        if (string.Equals(SynthesisTextBox.Text.Trim(), _lastAutoSynthesisSample, StringComparison.Ordinal))
        {
            _lastAutoSynthesisSample = GetSynthesisSample(_activeSynthesisLanguage);
            SynthesisTextBox.Text = _lastAutoSynthesisSample;
        }
    }

    private static string GetSynthesisSample(string language) =>
        language == "hu" ? HungarianSynthesisSample : EnglishSynthesisSample;

    private void LoadReferenceAudioForLanguage(string language)
    {
        var savedPath = _modelSettings.GetReferenceAudioPath(language);
        if (!string.IsNullOrWhiteSpace(savedPath) &&
            File.Exists(savedPath) &&
            string.Equals(Path.GetExtension(savedPath), ".wav", StringComparison.OrdinalIgnoreCase))
        {
            ReferenceAudioPathBox.Text = Path.GetFullPath(savedPath);
            return;
        }

        var recommendedPath = _manifest.FindPreferredReferenceAudio(language);
        ReferenceAudioPathBox.Text = recommendedPath ?? "";
        _modelSettings.SaveReferenceAudioPath(language, recommendedPath ?? "");
    }

    private void SaveCurrentReferenceAudio()
    {
        var path = ReferenceAudioPathBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(path))
        {
            _modelSettings.SaveReferenceAudioPath(_activeSynthesisLanguage, "");
            return;
        }

        if (File.Exists(path) &&
            string.Equals(Path.GetExtension(path), ".wav", StringComparison.OrdinalIgnoreCase))
        {
            _modelSettings.SaveReferenceAudioPath(_activeSynthesisLanguage, path);
        }
    }

    private void BrowseReferenceAudio_Click(object sender, RoutedEventArgs e)
    {
        var language = (SynthesisLanguageBox.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "en";
        var preferredDirectory = Path.Combine(_manifest.RootDirectory, "imports", language);
        if (!Directory.Exists(preferredDirectory))
            preferredDirectory = _manifest.RootDirectory;
        Directory.CreateDirectory(preferredDirectory);

        var dialog = new OpenFileDialog
        {
            Title = "Choose a local voice-reference WAV",
            Filter = "WAV audio (*.wav)|*.wav",
            CheckFileExists = true,
            Multiselect = false,
            InitialDirectory = preferredDirectory
        };

        if (dialog.ShowDialog(this) == true)
        {
            ReferenceAudioPathBox.Text = Path.GetFullPath(dialog.FileName);
            _activeSynthesisLanguage = language;
            SaveCurrentReferenceAudio();
        }
    }

    private async void GenerateSpeech_Click(object sender, RoutedEventArgs e)
    {
        if (_completeValidationRunning || _voiceTrainingBusy) return;
        if (!_localModel.IsPrepared)
        {
            MessageBox.Show(this, "Prepare the local model first.", "Local model not ready",
                MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var language = GetSelectedSynthesisLanguage();
        if (!string.Equals(language, _activeSynthesisLanguage, StringComparison.OrdinalIgnoreCase))
        {
            SaveCurrentReferenceAudio();
            _activeSynthesisLanguage = language;
            LoadReferenceAudioForLanguage(language);
        }
        SaveCurrentReferenceAudio();

        GenerateSpeechButton.IsEnabled = false;
        OpenGeneratedAudioButton.IsEnabled = false;
        LocalModelStatusText.Text = "Generating speech locally with ONNX Runtime CPU…";

        try
        {
            var outputPath = await _localModel.GenerateAsync(
                SynthesisTextBox.Text,
                ReferenceAudioPathBox.Text.Trim(),
                language,
                AppendModelLog);

            GeneratedAudioPathText.Text = outputPath;
            OpenGeneratedAudioButton.IsEnabled = File.Exists(outputPath);
            LocalModelStatusText.Text =
                $"Generation completed locally ({language.ToUpperInvariant()}). No network access was enabled for inference.";
            AppendModelLog("Generated WAV: " + outputPath);
        }
        catch (Exception ex)
        {
            LocalModelStatusText.Text = "Local speech generation failed. No upload was performed.";
            AppendModelLog(ex.Message);
            MessageBox.Show(
                this,
                "Speech generation failed.\n\n" + ex.Message,
                "Local synthesis failed",
                MessageBoxButton.OK,
                MessageBoxImage.Error);
        }
        finally
        {
            GenerateSpeechButton.IsEnabled = _localModel.IsPrepared;
        }
    }


    private async void LoadBatchRecordings_Click(object sender, RoutedEventArgs e)
    {
        if (_batchRunning) return;
        var language = GetSelectedSynthesisLanguage();
        try
        {
            var entries = await _manifest.LoadRecordingsAsync(language);
            var entriesByPrompt = entries.ToDictionary(x => x.PromptId, StringComparer.OrdinalIgnoreCase);
            var prompts = PromptLibrary.Load(language);
            _batchItems.Clear();

            // Follow the curated prompt-library order, not alphabetical filename order.
            foreach (var prompt in prompts)
            {
                if (!entriesByPrompt.TryGetValue(prompt.Id, out var entry))
                {
                    AppendBatchLog($"Skipped {prompt.Id}: no matching recording is indexed for {language}.");
                    continue;
                }

                var recordingPath = Path.GetFullPath(Path.Combine(_manifest.RootDirectory, entry.RelativePath));
                _batchItems.Add(new BatchRecordingItem(entry, prompt.Text, recordingPath));
            }

            foreach (var item in _batchItems) item.IsSelected = true;
            _batchLoadedLanguage = language;
            BatchStatusText.Text = $"Loaded {_batchItems.Count} {language.ToUpperInvariant()} recordings. All are selected by default.";
            BatchProgressBar.Value = 0;
        }
        catch (Exception ex)
        {
            BatchStatusText.Text = $"Could not load recordings: {ex.Message}";
        }
    }

    private void SelectAllBatch_Click(object sender, RoutedEventArgs e)
    {
        foreach (var item in _batchItems) item.IsSelected = true;
        BatchRecordingsGrid.Items.Refresh();
    }

    private void SelectNoneBatch_Click(object sender, RoutedEventArgs e)
    {
        foreach (var item in _batchItems) item.IsSelected = false;
        BatchRecordingsGrid.Items.Refresh();
    }

    private void AppendBatchLog(string message)
    {
        _ = Dispatcher.BeginInvoke(new Action(() =>
        {
            BatchLogText.AppendText(message + Environment.NewLine);
            BatchLogText.ScrollToEnd();
        }));
    }

    private async void StartBatch_Click(object sender, RoutedEventArgs e)
    {
        if (_batchRunning || _completeValidationRunning || _voiceTrainingBusy) return;
        if (!_localModel.IsPrepared)
        {
            MessageBox.Show(this, "Prepare the local model first.", "Local model not ready",
                MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var language = GetSelectedSynthesisLanguage();
        if (!string.Equals(language, _batchLoadedLanguage, StringComparison.OrdinalIgnoreCase))
        {
            MessageBox.Show(this, "The selected language has changed. Load its recordings before starting the batch.",
                "Reload batch recordings", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var selected = _batchItems.Where(x => x.IsSelected).ToList();
        if (selected.Count == 0)
        {
            MessageBox.Show(this, "Select at least one recording to process.", "Nothing selected",
                MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        var missing = selected.Where(x => !File.Exists(x.RecordingPath)).ToList();
        if (missing.Count > 0)
        {
            MessageBox.Show(this,
                $"There are {missing.Count} selected recordings whose WAV files are missing. Reload the list after checking the local dataset folder.",
                "Missing source recordings", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        _batchRunning = true;
        SetBatchControlsEnabled(false);
        BatchLogText.Clear();
        BatchProgressBar.Minimum = 0;
        BatchProgressBar.Maximum = selected.Count;
        BatchProgressBar.Value = 0;
        var succeeded = 0;
        var failed = 0;
        var batchFolder = Path.Combine(_localModel.OutputDirectory,
            $"Batch-{language}-{DateTime.Now:yyyyMMdd-HHmmss}");
        Directory.CreateDirectory(batchFolder);

        try
        {
            BatchStatusText.Text = $"Starting {language.ToUpperInvariant()} batch: {selected.Count} recordings.";
            for (var index = 0; index < selected.Count; index++)
            {
                var item = selected[index];
                BatchStatusText.Text = $"Processing {index + 1}/{selected.Count}: {item.Entry.PromptId}";
                AppendBatchLog($"[{index + 1}/{selected.Count}] {item.Entry.PromptId} — {Path.GetFileName(item.RecordingPath)}");

                try
                {
                    var safePromptId = string.Concat(item.Entry.PromptId.Select(ch =>
                        char.IsLetterOrDigit(ch) || ch == '-' || ch == '_' ? ch : '-'));
                    var outputPath = Path.Combine(batchFolder, $"{safePromptId}.wav");
                    await _localModel.GenerateAsync(
                        item.PromptText,
                        item.RecordingPath,
                        language,
                        AppendBatchLog,
                        outputPath);
                    succeeded++;
                    AppendBatchLog($"Saved: {outputPath}");
                }
                catch (Exception ex)
                {
                    failed++;
                    AppendBatchLog($"FAILED {item.Entry.PromptId}: {ex.Message}");
                }

                BatchProgressBar.Value = index + 1;
            }

            BatchStatusText.Text =
                $"Batch finished ({language.ToUpperInvariant()}): {succeeded} succeeded, {failed} failed out of {selected.Count}.";
            AppendBatchLog("Batch completed. Original recordings were not modified.");
            if (succeeded > 0)
            {
                GeneratedAudioPathText.Text = batchFolder;
                OpenGeneratedAudioButton.IsEnabled = false;
                OpenBatchFolderButton.IsEnabled = true;
            }
        }
        finally
        {
            _batchRunning = false;
            SetBatchControlsEnabled(true);
        }
    }

    private void SetBatchControlsEnabled(bool enabled)
    {
        var canInteract = enabled && !_voiceTrainingBusy;
        SynthesisLanguageBox.IsEnabled = canInteract;
        LoadBatchRecordingsButton.IsEnabled = canInteract;
        SelectAllBatchButton.IsEnabled = canInteract;
        SelectNoneBatchButton.IsEnabled = canInteract;
        StartBatchButton.IsEnabled = canInteract && _localModel.IsPrepared;
        GenerateSpeechButton.IsEnabled = canInteract && _localModel.IsPrepared;
        BatchRecordingsGrid.IsEnabled = canInteract;
        AnalyzeGeneratedAudioButton.IsEnabled = canInteract;
        UpdateSpeechRecognitionAvailability();
        UpdateCompleteVoiceValidationAvailability();
        UpdateVoiceTrainingAvailability();
    }

    private void OpenBatchFolder_Click(object sender, RoutedEventArgs e)
    {
        var folder = GeneratedAudioPathText.Text;
        if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
        {
            MessageBox.Show(this, "No batch output folder is available yet.",
                "Batch folder not found", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo("explorer.exe", folder) { UseShellExecute = true });
    }

    private void OpenGeneratedAudio_Click(object sender, RoutedEventArgs e)
    {
        var outputPath = GeneratedAudioPathText.Text;
        if (string.IsNullOrWhiteSpace(outputPath) || !File.Exists(outputPath))
        {
            MessageBox.Show(this, "No generated WAV file is available yet.",
                "Generated audio not found", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        Process.Start(new ProcessStartInfo(outputPath) { UseShellExecute = true });
    }

    private void OpenDataFolder_Click(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(_manifest.RootDirectory);
        Process.Start(new ProcessStartInfo("explorer.exe", _manifest.RootDirectory) { UseShellExecute = true });
    }

    protected override async void OnClosed(EventArgs e)
    {
        if (_voiceTraining.CanRequestStop) _voiceTraining.RequestStop();
        _mmsVitsPersonalVoice.RequestStop();
        StopAudioComparisonPlayback(updateStatus: false);
        if (_recorder.IsRecording) await _recorder.StopAsync();
        _recorder.Dispose();
        base.OnClosed(e);
    }
}
