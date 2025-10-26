import numpy as np
import scipy.sparse as sp
import os

def splitData(dataY, splitPath, nfold, seed_cross, crossKey='cross'):
    neg_pos_ratio = 1  # 5 or 10 if you want to change the ratio later

    index_pos = np.array(np.where(dataY == 1))  # (2,1923)
    index_neg = np.array(np.where(dataY == 0))  # (2,1068573)

    pos_num = len(index_pos[0])  # 1923
    neg_num = int(pos_num * neg_pos_ratio)  # 1923

    np.random.seed(seed_cross)
    np.random.shuffle(index_pos.T)
    np.random.seed(seed_cross)
    np.random.shuffle(index_neg.T)
    index_neg = index_neg[:, :neg_num]  # (2,1923)

    cross_fold_index_pos = np.array([temp % nfold for temp in range(len(index_pos[0]))])
    cross_fold_index_neg = np.array([temp % nfold for temp in range(len(index_neg[0]))])

    for kfold in range(nfold):
        cross_tra_fold_pos = index_pos.T[cross_fold_index_pos != kfold]
        cross_tes_fold_pos = index_pos.T[cross_fold_index_pos == kfold]
        cross_tra_fold_neg = index_neg.T[cross_fold_index_neg != kfold]
        cross_tes_fold_neg = index_neg.T[cross_fold_index_neg == kfold]

        cross_tra_fold = np.vstack((cross_tra_fold_pos, cross_tra_fold_neg))
        cross_tes_fold = np.vstack((cross_tes_fold_pos, cross_tes_fold_neg))

        cross_tra_data = np.hstack((cross_tra_fold, dataY[cross_tra_fold[:, 0], cross_tra_fold[:, 1]].reshape(-1, 1)))
        cross_tes_data = np.hstack((cross_tes_fold, dataY[cross_tes_fold[:, 0], cross_tes_fold[:, 1]].reshape(-1, 1)))
        cross_tra_matx = sp.coo_matrix((cross_tra_data[:, 2], (cross_tra_data[:, 0], cross_tra_data[:, 1])), 
                                      shape=(dataY.shape[0], dataY.shape[1])).toarray()
        cross_tes_matx = sp.coo_matrix((cross_tes_data[:, 2], (cross_tes_data[:, 0], cross_tes_data[:, 1])), 
                                      shape=(dataY.shape[0], dataY.shape[1])).toarray()

        np.savetxt(os.path.join(splitPath, f'{crossKey}_tra_kfold{kfold}_seed{seed_cross}.txt'), 
                  cross_tra_data, fmt='%d', delimiter=',')
        np.savetxt(os.path.join(splitPath, f'{crossKey}_tes_kfold{kfold}_seed{seed_cross}.txt'), 
                  cross_tes_data, fmt='%d', delimiter=',')

        cross_tra_data_total = cross_tra_data[cross_tra_data[:, -1] == 1][:, :-1]
        cross_tes_data_total = cross_tes_data[cross_tes_data[:, -1] == 1][:, :-1]
        cross_tra_data_total[:, 1] += dataY.shape[0]
        cross_tes_data_total[:, 1] += dataY.shape[0]
        np.savetxt(os.path.join(splitPath, f'{crossKey}_tra_kfold{kfold}_seed{seed_cross}_total.txt'), 
                  cross_tra_data_total, fmt='%d', delimiter=' ')
        np.savetxt(os.path.join(splitPath, f'{crossKey}_tes_kfold{kfold}_seed{seed_cross}_total.txt'), 
                  cross_tes_data_total, fmt='%d', delimiter=' ')

if __name__ == "__main__":
    nfold = 5
    seed_cross = 1
    DATASET = 'LuoDTI'

    # Correct absolute paths
    base_dir = r'F:\Ruthwik\Btech\Mini Project\MIDTI-main\MIDTI-main'
    dataPath = os.path.join(base_dir, 'dataset', DATASET)
    usedDataPath = os.path.join(dataPath, 'used_data')
    splitPath = os.path.join(dataPath, 'input')

    # Create directories if they don't exist
    os.makedirs(usedDataPath, exist_ok=True)
    os.makedirs(splitPath, exist_ok=True)

    data_file = os.path.join(usedDataPath, 'mat_drug_protein.txt')
    
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Required data file not found at: {data_file}\n"
                              f"Please ensure:"
                              f"\n1. The file 'mat_drug_protein.txt' exists in {usedDataPath}"
                              f"\n2. The file contains space-delimited matrix data")
    
    dataY = np.loadtxt(data_file, dtype=float, delimiter=' ')
    splitData(dataY, splitPath, nfold, seed_cross)