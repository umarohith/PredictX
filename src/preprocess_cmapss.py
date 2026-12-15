import os
import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

index_cols = ['unit_id', 'time_cycles']
setting_cols = ['setting_1', 'setting_2', 'setting_3']
sensor_cols = [f's_{i}' for i in range(1, 22)]
col_names = index_cols + setting_cols + sensor_cols

def preprocess_cmapss_fd001(
    train_path='data/raw/train_FD001.txt',
    test_path='data/raw/test_FD001.txt',
    rul_path='data/raw/RUL_FD001.txt',
    rul_clip=125,
    output_dir='data/processed'
):
    os.makedirs(output_dir, exist_ok=True)
    train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=col_names)
    test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=col_names)
    true_rul_df = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['RUL'])

    max_cycles_train = train_df.groupby('unit_id')['time_cycles'].max().reset_index()
    max_cycles_train.columns = ['unit_id', 'max_cycle']
    train_df = train_df.merge(max_cycles_train, on='unit_id', how='left')
    train_df['RUL'] = (train_df['max_cycle'] - train_df['time_cycles']).clip(upper=rul_clip)
    train_df.drop(columns=['max_cycle'], inplace=True)

    max_cycles_test = test_df.groupby('unit_id')['time_cycles'].max().reset_index()
    max_cycles_test.columns = ['unit_id', 'max_cycle']
    true_rul_df['unit_id'] = true_rul_df.index + 1
    max_cycles_test = max_cycles_test.merge(true_rul_df, on='unit_id', how='left')
    max_cycles_test['total_life'] = max_cycles_test['max_cycle'] + max_cycles_test['RUL']

    test_df = test_df.merge(max_cycles_test[['unit_id', 'total_life']], on='unit_id', how='left')
    test_df['RUL'] = (test_df['total_life'] - test_df['time_cycles']).clip(upper=rul_clip)
    test_df.drop(columns=['total_life'], inplace=True)

    feature_cols = setting_cols + sensor_cols
    constant_cols = [col for col in feature_cols if train_df[col].nunique() <= 1]
    useful_features = [col for col in feature_cols if col not in constant_cols]

    train_df.drop(columns=constant_cols, inplace=True)
    test_df.drop(columns=constant_cols, inplace=True)

    scaler = MinMaxScaler()
    train_df[useful_features] = scaler.fit_transform(train_df[useful_features])
    test_df[useful_features] = scaler.transform(test_df[useful_features])

    train_df.to_csv(os.path.join(output_dir, 'train_FD001_processed.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, 'test_FD001_processed.csv'), index=False)
    joblib.dump(scaler, os.path.join('models', 'fd001_scaler.pkl'))
    joblib.dump(useful_features, os.path.join('models', 'fd001_features.pkl'))
    print(f"C-MAPSS done. Retained features: {len(useful_features)}")

if __name__ == '__main__':
    preprocess_cmapss_fd001()
