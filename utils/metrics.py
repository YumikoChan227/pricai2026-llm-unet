import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def SSD(y, y_pred):
    y = np.squeeze(y, axis=-1)
    y_pred = np.squeeze(y_pred, axis=-1)
    return np.sum(np.square(y - y_pred), axis=1)  # shape [N]



def MAD(y, y_pred):
    y = np.squeeze(y, axis=-1)
    y_pred = np.squeeze(y_pred, axis=-1)
    return np.max(np.abs(y - y_pred), axis=1)



def PRD(y, y_pred):
    """
    y, y_pred: shape (N, T, 1) or (N, T)
    """
    y = np.squeeze(y, axis=-1) if y.ndim == 3 else y
    y_pred = np.squeeze(y_pred, axis=-1) if y_pred.ndim == 3 else y_pred

    num = np.sum((y - y_pred) ** 2, axis=1)
    den = np.sum(y ** 2, axis=1)
    prd = 100 * np.sqrt(num / den)
    return prd




def COS_SIM(y, y_pred):
    y = np.squeeze(y, axis=-1)
    y_pred = np.squeeze(y_pred, axis=-1)
    cos_sim = []
    for idx in range(len(y)):
        val = cosine_similarity(y[idx].reshape(1, -1), y_pred[idx].reshape(1, -1))[0, 0]
        cos_sim.append(val)
    return np.array(cos_sim)  # shape: [N]


    
def SNR(y1, y2):
    y1 = np.squeeze(y1, axis=-1)
    y2 = np.squeeze(y2, axis=-1)
    N = np.sum(np.square(y1), axis=1)
    D = np.sum(np.square(y2 - y1), axis=1)
    return 10 * np.log10(N / D)

    
def SNR_improvement(y_in, y_out, y_clean):
    return SNR(y_clean, y_out)-SNR(y_clean, y_in)
    
    
    
    
    
    
    