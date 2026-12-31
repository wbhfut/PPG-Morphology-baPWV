"""PPG preprocessing and beat quality control for the proposed model."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, savgol_filter, welch


@dataclass
class BeatRecord:
    waveforms: np.ndarray
    durations: np.ndarray
    centers_seconds: np.ndarray
    detected_peaks: int
    candidate_beats: int
    rejected_beats: int
    record_scale: float
    filtered_signal: np.ndarray
    detected_peak_indices: np.ndarray
    foot_indices: np.ndarray
    valid_intervals: np.ndarray
    rejected_intervals: np.ndarray
    rejection_reasons: tuple[str, ...]
    dominant_frequency_hz: float
    v2_valid_intervals: np.ndarray
    morphology_correlations: np.ndarray
    morphology_template: np.ndarray
    morphology_rejected_intervals: np.ndarray
    morphology_passed_intervals: np.ndarray
    morphology_passed_amplitude_p2p: np.ndarray
    subject_median_amplitude_p2p: float
    gross_amplitude_keep_mask: np.ndarray
    gross_amplitude_rejected_intervals: np.ndarray


MORPHOLOGY_CORRELATION_THRESHOLD=0.50
GROSS_AMPLITUDE_RATIO_THRESHOLD=5.0


def robust_record_filter(x, fs=200):
    x=np.asarray(x,dtype=np.float64)
    x=x-np.median(x)
    b,a=butter(3,[.5/(fs/2),10.0/(fs/2)],btype='band')
    y=filtfilt(b,a,x)
    scale=np.percentile(y,95)-np.percentile(y,5)
    scaled=(y-np.median(y))/max(scale,1e-8)
    smooth=savgol_filter(scaled,9,2)
    f,p=welch(smooth,fs,nperseg=min(4096,len(smooth)))
    band=(f>=.6)&(f<=3.0)
    if not band.any(): raise ValueError('No cardiac-band Welch bin')
    dominant=float(f[band][np.argmax(p[band])])
    return scaled, smooth, float(scale), dominant


def morphology_screen(waveforms, threshold=MORPHOLOGY_CORRELATION_THRESHOLD, eps=1e-8):
    """One-pass subject-internal morphology screen on temporary 0-1 scaled beats."""
    waveforms=np.asarray(waveforms,dtype=np.float64)
    if waveforms.ndim!=2 or len(waveforms)==0:
        return np.empty(0,dtype=float),np.empty(0,dtype=bool),np.empty(0,dtype=float)
    lo=waveforms.min(axis=1,keepdims=True); span=waveforms.max(axis=1,keepdims=True)-lo
    scaled=(waveforms-lo)/(span+eps)
    template=np.median(scaled,axis=0)
    centered=scaled-scaled.mean(axis=1,keepdims=True)
    tc=template-template.mean()
    denom=np.sqrt(np.sum(centered**2,axis=1)*np.sum(tc**2))
    corr=np.divide(centered@tc,denom,out=np.full(len(scaled),-1.0),where=denom>0)
    return corr,corr>=threshold,template


def gross_amplitude_screen(waveforms, ratio_threshold=GROSS_AMPLITUDE_RATIO_THRESHOLD, eps=1e-8):
    """One-pass subject-internal upper amplitude screen on record-scaled beats."""
    waveforms=np.asarray(waveforms,dtype=np.float64)
    if waveforms.ndim!=2 or len(waveforms)==0:
        return np.empty(0),np.nan,np.empty(0),np.empty(0,dtype=bool)
    amplitude=np.ptp(waveforms,axis=1)
    median=float(np.median(amplitude))
    ratio=amplitude/(median+eps)
    return amplitude,median,ratio,amplitude<=ratio_threshold*median


def process_signal(x, fs=200):
    y,smooth,scale,dominant=robust_record_filter(x,fs)
    period=fs/dominant
    peaks,_=find_peaks(smooth,distance=max(int(.55*period),int(.30*fs)),prominence=max(.03,.12*np.std(smooth)))
    feet=np.unique(np.asarray([left+int(np.argmin(y[left:right+1])) for left,right in zip(peaks[:-1],peaks[1:])],dtype=int))
    waves=[];dur=[];centers=[];valid_intervals=[];rejected_intervals=[];reasons=[]
    candidate=max(0,len(feet)-1); rejected=0
    for start,end in zip(feet[:-1],feet[1:]):
        d=(end-start)/fs; beat=y[start:end+1]
        if not (.35<=d<=2.0) or len(beat)<9:
            rejected+=1;rejected_intervals.append((start,end));reasons.append('duration');continue
        beat_smooth=savgol_filter(beat,9,2);peak=int(np.argmax(beat_smooth)); amplitude=beat_smooth[peak]-beat_smooth[0]
        edge=max(1,int(.08*len(beat)))
        if amplitude<.15:
            rejected+=1;rejected_intervals.append((start,end));reasons.append('low_amplitude');continue
        if peak<edge or peak>=len(beat)-edge:
            rejected+=1;rejected_intervals.append((start,end));reasons.append('peak_at_edge');continue
        waveform=np.interp(np.linspace(0,1,256),np.linspace(0,1,len(beat)),beat)
        waves.append(waveform.astype(np.float32));dur.append(d);centers.append((start+end)/(2*fs));valid_intervals.append((start,end))
    v2_waves=np.asarray(waves,dtype=np.float32).reshape(-1,256)
    v2_intervals=np.asarray(valid_intervals,dtype=int).reshape(-1,2)
    corr,keep,template=morphology_screen(v2_waves)
    morphology_rejected=v2_intervals[~keep]
    for interval in morphology_rejected:
        rejected_intervals.append(tuple(interval));reasons.append('morphology_correlation')
    rejected+=int((~keep).sum())
    morph_waves=v2_waves[keep]; morph_intervals=v2_intervals[keep]
    amplitude,amplitude_median,amplitude_ratio,amplitude_keep=gross_amplitude_screen(morph_waves)
    gross_rejected=morph_intervals[~amplitude_keep]
    for interval in gross_rejected:
        rejected_intervals.append(tuple(interval));reasons.append('gross_amplitude')
    rejected+=int((~amplitude_keep).sum())
    morph_dur=np.asarray(dur,dtype=np.float32)[keep]
    morph_centers=np.asarray(centers,dtype=np.float32)[keep]
    return BeatRecord(morph_waves[amplitude_keep],morph_dur[amplitude_keep],
                      morph_centers[amplitude_keep],
                      len(peaks),candidate,rejected,scale,y.astype(np.float32),peaks,feet,
                      morph_intervals[amplitude_keep],np.asarray(rejected_intervals,dtype=int).reshape(-1,2),
                      tuple(reasons),dominant,v2_intervals,corr,
                      np.asarray(template,dtype=np.float32),np.asarray(morphology_rejected,dtype=int).reshape(-1,2),
                      morph_intervals,np.asarray(amplitude,dtype=np.float32),amplitude_median,
                      np.asarray(amplitude_keep,dtype=bool),np.asarray(gross_rejected,dtype=int).reshape(-1,2))


def deterministic_selection(record, recording_duration, k=32):
    """Return (stratum, beat) pairs without borrowing or duplication."""
    edges=np.linspace(0,recording_duration,k+1); members=[]
    for j in range(k):
        idx=np.flatnonzero((record.centers_seconds>=edges[j]) & (record.centers_seconds<(edges[j+1] if j<k-1 else edges[j+1]+1e-9)))
        if len(idx): members.append((j,idx))
    if len(record.waveforms)<k:
        return [(j,int(i)) for j,idx in members for i in idx]
    return [(j,int(idx[np.argmin(abs(record.centers_seconds[idx]-(edges[j]+edges[j+1])/2))])) for j,idx in members]


def deterministic_bag(record, recording_duration, k=32):
    return [i for _,i in deterministic_selection(record,recording_duration,k)]
