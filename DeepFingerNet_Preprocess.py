import numpy as np
import mne
import scipy.io, scipy.interpolate
import plotly.express as px
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler

# Constants
L_FREQ, H_FREQ = 1, 300  # Lower and upper filtration bounds
CHANNELS_NUM = 48  # Number of channels in ECoG data
WAVELET_NUM = 40  # Number of wavelets in the indicated frequency range
DOWNSAMPLE_FS = 100  # Desired sampling rate
TIME_DELAY_SECS = 0.2  # Time delay hyperparameter
CURRENT_FS = DOWNSAMPLE_FS

def reshape_column_ecog_data(multichannel_signal: np.ndarray) -> np.ndarray:
    """Reshape ECoG data to (features, time)."""
    return multichannel_signal.T

def filter_ecog_data(multichannel_signal: np.ndarray, fs=1000, powerline_freq=50) -> np.ndarray:
    """Filter ECoG data by removing harmonics and powerline noise."""
    harmonics = np.array([i * powerline_freq for i in range(1, (fs // 2) // powerline_freq)])
    signal_filtered = mne.filter.filter_data(multichannel_signal, fs, l_freq=L_FREQ, h_freq=H_FREQ)
    signal_removed_powerline_noise = mne.filter.notch_filter(signal_filtered, fs, freqs=harmonics)
    return signal_removed_powerline_noise

def normalize(multichannel_signal: np.ndarray, return_values=False):
    """Normalize ECoG data by removing the mean and scaling by standard deviation."""
    means = np.mean(multichannel_signal, axis=1, keepdims=True)
    stds = np.std(multichannel_signal, axis=1, keepdims=True)
    transformed_data = (multichannel_signal - means) / stds
    common_average = np.median(transformed_data, axis=0, keepdims=True)
    transformed_data = transformed_data - common_average
    return (transformed_data, (means, stds)) if return_values else transformed_data

def compute_spectrograms(multichannel_signal: np.ndarray, fs=1000, freqs=np.logspace(np.log10(L_FREQ), np.log10(H_FREQ), WAVELET_NUM), output_type='power') -> np.ndarray:
    """Compute spectrograms using wavelet transforms."""
    num_of_channels = len(multichannel_signal)
    spectrograms = mne.time_frequency.tfr_array_morlet(multichannel_signal.reshape(1, num_of_channels, -1), sfreq=fs, freqs=freqs, output=output_type, verbose=10, n_jobs=6)[0]
    return spectrograms

def downsample_spectrograms(spectrograms: np.ndarray, cur_fs=1000, needed_hz=H_FREQ, new_fs=None) -> np.ndarray:
    """Downsample spectrograms to the desired sampling rate."""
    new_fs = new_fs or needed_hz * 2
    downsampling_coef = cur_fs // new_fs
    assert downsampling_coef > 1, "Downsampling coefficient must be greater than 1."
    return spectrograms[:, :, ::downsampling_coef]

def normalize_spectrograms_to_db(spectrograms: np.ndarray, convert=False) -> np.ndarray:
    """Convert spectrograms to dB scale if needed."""
    return np.log10(spectrograms + 1e-12) if convert else spectrograms

def interpolate_fingerflex(finger_flex: np.ndarray, cur_fs=1000, true_fs=25, needed_hz=DOWNSAMPLE_FS, interp_type='cubic') -> np.ndarray:
    """Interpolate finger flexion data to match the desired sampling rate."""
    downscaling_ratio = cur_fs // true_fs
    finger_flex_true_fs = finger_flex[:, ::downscaling_ratio]
    finger_flex_true_fs = np.c_[finger_flex_true_fs, finger_flex_true_fs.T[-1]]
    upscaling_ratio = needed_hz // true_fs
    ts = np.arange(finger_flex_true_fs.shape[1]) * upscaling_ratio
    interpolated_finger_flex_funcs = [scipy.interpolate.interp1d(ts, finger_flex_true_fs_ch, kind=interp_type) for finger_flex_true_fs_ch in finger_flex_true_fs]
    ts_needed_hz = np.arange(finger_flex_true_fs.shape[1] * upscaling_ratio)[:-upscaling_ratio]
    interpolated_finger_flex = np.array([[func(t) for t in ts_needed_hz] for func in interpolated_finger_flex_funcs])
    return interpolated_finger_flex

def crop_for_time_delay(finger_flex: np.ndarray, spectrograms: np.ndarray, time_delay_sec: float, fs: int) -> tuple:
    """Crop data to account for time delay between brain waves and movements."""
    time_delay = int(time_delay_sec * fs)
    finger_flex_cropped = finger_flex[..., time_delay:]
    spectrograms_cropped = spectrograms[..., :spectrograms.shape[2] - time_delay]
    return finger_flex_cropped, spectrograms_cropped

def visualize_signal(multichannel_signal: np.ndarray, channel_num: int, second_num: int, fs=DOWNSAMPLE_FS):
    """Visualize a section of the multi-channel signal."""
    df_channel = pd.DataFrame(data=np.column_stack((np.arange(fs), multichannel_signal[channel_num][second_num * fs:second_num * fs + fs])), columns=["t", "V"])
    fig = px.line(df_channel, x="t", y="V", title=f'channel_{channel_num}')
    fig.show()

def load_data(ecog_data_path, fingerflex_data_path) -> tuple:
    """Load ECoG and finger flexion data."""
    return np.load(ecog_data_path), np.load(fingerflex_data_path)

def save_processed_data(ecog_data, fingerflex_data, path, val=None, add_name="_1_300HZ", reshape=False):
    """Save processed data to the specified path."""
    ecog_path = f"{path}/{'val' if val else 'train'}/ecog_data{add_name}.npy"
    fingerflex_path = f"{path}/{'val' if val else 'train'}/fingerflex_data{add_name}.npy"
    if reshape:
        ecog_data = ecog_data.reshape(CHANNELS_NUM * WAVELET_NUM, -1)
    np.save(ecog_path, ecog_data)
    np.save(fingerflex_path, fingerflex_data)

# Main processing pipeline
def process_data(data_path, save_path, is_val=False):
    """Process ECoG and finger flexion data."""
    data = scipy.io.loadmat(data_path)
    finger_flex = reshape_column_ecog_data(data['train_dg' if not is_val else 'test_dg'].astype('float64'))
    ecog_data = reshape_column_ecog_data(data['train_data' if not is_val else 'test_data'].astype('float64'))

    # Process ECoG data
    ecog_filtered = filter_ecog_data(normalize(ecog_data))
    spectrograms = compute_spectrograms(ecog_filtered)
    spectrograms_downsampled = downsample_spectrograms(spectrograms, new_fs=DOWNSAMPLE_FS)
    spectrograms_db = normalize_spectrograms_to_db(spectrograms_downsampled)

    # Process finger flexion data
    finger_flex_interpolated = interpolate_fingerflex(finger_flex)

    # Crop for time delay
    finger_flex_cropped, spectrograms_cropped = crop_for_time_delay(finger_flex_interpolated, spectrograms_db, TIME_DELAY_SECS, CURRENT_FS)

    # Save processed data
    save_processed_data(spectrograms_cropped, finger_flex_cropped, save_path, val=is_val)

# Paths
DATA_PATH = 'E:/Phd Projects/DeepFingerNet/BCIIV_Dataset/pure_data/'
SAVE_PATH = 'E:/Phd Projects/DeepFingerNet/BCIIV_Dataset/data/'

# Process training and validation data
process_data(f'{DATA_PATH}/sub2_comp.mat', SAVE_PATH)
# process_data(f'{DATA_PATH}/sub2_testlabels.mat', SAVE_PATH, is_val=True)

# Load and scale data
ecog_data, fingerflex_data = load_data(f"{SAVE_PATH}/train/ecog_data.npy", f"{SAVE_PATH}/train/fingerflex_data.npy")
ecog_data_val, fingerflex_data_val = load_data(f"{SAVE_PATH}/val/ecog_data.npy", f"{SAVE_PATH}/val/fingerflex_data.npy")

# Scale finger flexion data
scaler = MinMaxScaler()
fingerflex_data_scaled = scaler.fit_transform(fingerflex_data.T).T
fingerflex_data_val_scaled = scaler.transform(fingerflex_data_val.T).T

# Scale ECoG data
transformer = RobustScaler(unit_variance=True, quantile_range=(0.1, 0.9))
ecog_data_scaled = transformer.fit_transform(ecog_data.T.reshape(-1, WAVELET_NUM * CHANNELS_NUM)).reshape(-1, WAVELET_NUM, CHANNELS_NUM).T
ecog_data_val_scaled = transformer.transform(ecog_data_val.T.reshape(-1, WAVELET_NUM * CHANNELS_NUM)).reshape(-1, WAVELET_NUM, CHANNELS_NUM).T

# Save scaled data
save_processed_data(ecog_data_scaled, fingerflex_data_scaled, SAVE_PATH)
save_processed_data(ecog_data_val_scaled, fingerflex_data_val_scaled, SAVE_PATH, val=True)