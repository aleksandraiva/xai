# data_handler.py
from copy import deepcopy
import os
import random
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
#from tensorflow.keras.preprocessing.sequence import pad_sequences
SCALE_EXCLUDED_COLS = {
            "time_series",
            "id",
            "Covenants Breach last 12 Month",
            "DPD 10 Days Flag",
            "Lead Syndicated Flag",
            "Commercial Property",
            "Syndicated Flag",
            "Default Flag",
        }

def build_evaluation_data(folder_path, exclude_filename=None, file_filter='5k'):
    """
    Load and combine CSV files from a folder, excluding a specific file and optionally filtering by substring.

    Parameters
    ----------
    folder_path : str
        Path to the folder containing CSV files.
    exclude_filename : str
        Filename to exclude from loading.
    file_filter : str
        Substring that must be in the filename to be loaded (default: '5k').

    Returns
    -------
    pd.DataFrame
        Combined DataFrame of all loaded CSV files.
    """
    csv_files = [
        f for f in os.listdir(folder_path)
        if f.endswith('.csv') and file_filter in f and f != exclude_filename
    ]

    df_list = []
    for file in csv_files:
        file_path = os.path.join(folder_path, file)
        print(f"Loading: {file}")
        df = pd.read_csv(file_path)
        df_list.append(df)

    if df_list:
        combined_df = pd.concat(df_list, ignore_index=True)
        print(f"Combined dataset shape: {combined_df.shape}")
        return combined_df
    else:
        print("No CSV files found (after exclusion).")
        return pd.DataFrame()
    
def load_data(file_path):
    """
    Load data from a CSV file into a pandas DataFrame.

    Parameters
    ----------
    file_path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    df = pd.read_csv(file_path)
    print(f"Loaded data shape: {df.shape} from {file_path}")
    return df

def preprocess_and_store_data(df, save_path, target_col='Default Flag', id_col='id', time_col='time_series', val_size: float = 0.0, test_size: float = 0.0, scale_excluded_columns: set[str] = SCALE_EXCLUDED_COLS, padding_value=-100.0):
    """
    Preprocess the data and save the processed sequences to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        Input data frame containing features, target, id, and time columns.
    save_path : str
        Path to save the processed CSV file.
    target_col : str
        Name of the target column.
    id_col : str
        Name of the customer ID column.
    time_col : str
        Name of the time column.
    val_size : float
        Proportion of the dataset to include in the validation split.
    test_size : float
        Proportion of the dataset to include in the test split.
    scale_excluded_columns : set[str]

        Set of columns to exclude from scaling. 
    padding_value : float
        Value used for padding sequences.
    """
    X_train_padded, y_train, X_test_padded, y_test, X_val_padded, y_val, scaler, feature_cols = preprocess_sequences(
        df,
        target_col=target_col,
        id_col=id_col,
        time_col=time_col,
        val_size=val_size,
        test_size=test_size,
        scale_excluded_columns=scale_excluded_columns,
        padding_value=padding_value,
        padd_y=False
    )
    
    # Save processed data as separate csvs
    np.savez_compressed(
        save_path,
        X_train=X_train_padded,
        y_train=y_train,
        X_test=X_test_padded,
        y_test=y_test,
        X_val=X_val_padded,
        y_val=y_val,
        feature_cols=feature_cols.to_numpy()
    )
    
    

def preprocess_sequences(df, target_col='Default Flag', id_col='id', time_col='time_series', val_size: float = 0.0, test_size: float = 0.0, scale_excluded_columns: set[str] = SCALE_EXCLUDED_COLS, padding_value=-100.0, padd_y=False):
    """
    Prepares scaled, padded sequences of features and corresponding targets for each customer.

    Parameters
    ----------
    df : pd.DataFrame
        Input data frame containing features, target, id, and time columns.
    target_col : str
        Name of the target column.
    id_col : str
        Name of the customer ID column.
    time_col : str
        Name of the time column.
    val_size : float
        Proportion of the dataset to include in the validation split.
    test_size : float
        Proportion of the dataset to include in the test split.
    scale_excluded_columns : set[str]
        Set of columns to exclude from scaling.
    sequence_length : int
        Length to which sequences should be padded/truncated.
    padding_value : float
        Value used for padding sequences.

    Returns
    -------
    tuple
        X_train_padded, y_train, X_test_padded, y_test, X_val_padded, y_val, scaler, feature_cols
    """
    # Get max sequence length from longest time period
    sequence_length = df.groupby(id_col).size().max()
    print("Determined sequence length:", sequence_length)

    # Validate columns
    if id_col == time_col:
        raise ValueError(f"ID column '{id_col}' and Time column '{time_col}' cannot be the same.")
    if id_col == target_col:
        raise ValueError(f"ID column '{id_col}' and Target column '{target_col}' cannot be the same.")
    if time_col == target_col:
        raise ValueError(f"Time column '{time_col}' and Target column '{target_col}' cannot be the same.")
    
    # Sort data
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(by=[id_col, time_col])

    
    # Target separation
    y = df[[id_col, target_col]]
    feature_cols = df.drop(columns=[target_col, time_col])
    feature_length = feature_cols.shape[1] - 1 # exclude id column from features
    print(f"Feature length: {feature_length}")
    
    # Split data
    X_train, y_train, X_test, y_test, X_val, y_val = train_test_split(
        feature_cols, y, id_col, test_size=test_size, val_size=val_size, random_seed=42
    )
    
    # Scale splitted data
    scaled_cols=list(set(X_train.columns) - scale_excluded_columns)
    scaler = StandardScaler()
    X_train.loc[:, scaled_cols] = scaler.fit_transform(X_train[scaled_cols])
    if val_size > 0.0:
        X_val.loc[:, scaled_cols] = scaler.transform(X_val[scaled_cols])
    if test_size > 0.0:
        X_test.loc[:, scaled_cols] = scaler.transform(X_test[scaled_cols])

    # Quickly save scaler into data folder for later inference on new unscaled samples
    scaler_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "scaler.joblib"))
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to: {scaler_path}")
 
    # Make sequences
    X_train_seq, y_train_seq, X_test_seq, y_test_seq, X_val_seq, y_val_seq = make_sequences(X_train, y_train, X_test, y_test, X_val, y_val,
        id_col
    )
    
    # Pad sequences
    X_train_padded = pad_sequences(X_train_seq, sequence_length, feature_length=feature_length, padding_value=padding_value)
    X_test_padded = pad_sequences(X_test_seq, sequence_length, feature_length=feature_length, padding_value=padding_value)
    X_val_padded = pad_sequences(X_val_seq, sequence_length, feature_length=feature_length, padding_value=padding_value)

    # Pad target sequences
    y_train_padded = pad_target_sequences(y_train_seq, sequence_length, padding_value=padding_value)
    y_test_padded = pad_target_sequences(y_test_seq, sequence_length, padding_value=padding_value)
    y_val_padded = pad_target_sequences(y_val_seq, sequence_length, padding_value=padding_value)
    
    # Extract last target value (1D arrays)
    y_train_last = extract_last_target(y_train_seq)
    y_test_last = extract_last_target(y_test_seq)
    y_val_last = extract_last_target(y_val_seq)
    
    #print("Types:", type(X_train_padded), type(y_train_padded))
    print("X padded shape:", X_train_padded.shape, "y padded shape:", y_train_padded.shape, "y last shape:", y_train_last.shape)

    if padd_y:
        return X_train_padded, y_train_padded, X_test_padded, y_test_padded, X_val_padded, y_val_padded, scaler, feature_cols
    else:
        return X_train_padded, y_train_last, X_test_padded, y_test_last, X_val_padded, y_val_last, scaler, feature_cols
    

def train_test_split(X, y, id_col, test_size=0.3, val_size=0.2, random_seed=42):
    """
    Splits the dataset into training, validation, and test sets based on unique IDs.

    Parameters
    ----------
    X : pd.DataFrame
        Feature dataframe.
    y : pd.DataFrame
        Target dataframe.
    id_col : str
        Name of the ID column.
    test_size : float
        Proportion of the dataset to include in the test split.
    val_size : float
        Proportion of the training set to include in the validation split.
    random_seed : int
        Random seed for reproducibility.  
           
    Returns
    -------
    tuple
        X_train, y_train, X_val, y_val, X_test, y_test dataframes.        
    """
    unique_ids = np.array(X[id_col].unique())
    ids = list(unique_ids) 
    random.Random(random_seed).shuffle(ids)

    n = len(ids)
    test_n = int(n * test_size)
    val_n = int(n * val_size)
    train_n = n - test_n - val_n
    
    train_ids = ids[:train_n]
    val_ids = ids[train_n:train_n + val_n]
    test_ids = ids[train_n + val_n:]

    # just for now until we have decided how to handle input data to dashboard in detail
    path = os.path.join(os.path.dirname(__file__), "..", "data", "test_ids.joblib")
    path = os.path.abspath(path)
    joblib.dump(test_ids, path)
    
    X_train = X.loc[X[id_col].isin(train_ids)]
    y_train = y.loc[y[id_col].isin(train_ids)]
    X_val = X.loc[X[id_col].isin(val_ids)]
    y_val = y.loc[y[id_col].isin(val_ids)]
    X_test = X.loc[X[id_col].isin(test_ids)]
    y_test = y.loc[y[id_col].isin(test_ids)]
    
    return X_train, y_train, X_test, y_test, X_val, y_val

def preprocess_sequences_for_inference(
    df,
    scaler,
    feature_cols,
    target_col: str = "Default Flag",
    id_col: str = "id",
    time_col: str = "time_series",
    sequence_length: int | None = None,
    scale_excluded_columns: set[str] = SCALE_EXCLUDED_COLS,
    padding_value: float = -100.0,
    padd_y: bool = False,
):
    """
    Prepares scaled, padded sequences for inference on NEW data (no train/val/test split).
    Added to be able to handle new data provided by the user in the dashboard. We might have to discuss if
    we need this at all or if we want another form of input data in the dashboard.

    This function assumes that:
    - `scaler` has already been FIT on training data.
    - `feature_cols` describes the feature columns used during training
      (typically the `feature_cols` returned from `preprocess_sequences`).
    - `sequence_length` is the same as used during training.

    Parameters
    ----------
    df : pd.DataFrame
        New input data (e.g. user-uploaded CSV) containing at least the
        columns in `feature_cols`, plus `time_col` and optionally `target_col`.
    scaler : sklearn.preprocessing.StandardScaler
        Fitted scaler from training.
    feature_cols : Union[pd.DataFrame, Sequence[str]]
        Feature columns used during training. Can be the DataFrame returned
        by `preprocess_sequences` or simply a list of column names.
        It MUST include the ID column as first column, like in training.
    target_col : str
        Name of the target column. If not present in `df`, no targets
        are returned (y will be None).
    id_col : str
        Name of the customer ID column.
    time_col : str
        Name of the time column.
    sequence_length : int, optional
        Sequence length used during training. If None, it is inferred
        from the data (max length per id), but for model inference you
        should pass the training sequence length explicitly.
    scale_excluded_columns : set[str]
        Set of columns to exclude from scaling.
    padding_value : float
        Value used for padding sequences.
    padd_y : bool
        If True, also return padded target sequences; otherwise only
        the last target per sequence is returned (if available).

    Returns
    -------
    tuple
        If target_col in df:
            - if padd_y:
                (X_padded, y_padded, y_last, feature_cols)
            - else:
                (X_padded, y_last, feature_cols)
        If target_col not in df:
            - (X_padded, None, feature_cols)
    """
    df = df.copy()

    # Sort data
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(by=[id_col, time_col])

    # Determine which feature columns to use, consistent with training
    if isinstance(feature_cols, pd.DataFrame):
        feat_col_names = list(feature_cols.columns)
    else:
        # assume it's an iterable of column names
        feat_col_names = list(feature_cols)

    # X must contain the same feature columns (including id)
    X = df[feat_col_names]

    # Scale using existing scaler (no fitting!)
    scaled_cols = list(scaler.feature_names_in_)
    X.loc[:, scaled_cols] = scaler.transform(X[scaled_cols])

    # Determine sequence length if not given (but for real inference you should pass it)
    if sequence_length is None:
        sequence_length = df.groupby(id_col).size().max()
        print(
            "Warning: sequence_length was not provided, "
            f"inferred as {sequence_length} from inference data. "
            "For model inference, you should pass the training sequence_length."
        )

    # Feature length (exclude id column)
    feature_length = X.shape[1] - 1

    # Build sequences per id (same logic as make_sequences, but for a single split)
    X_sequences = [
        group.values[:, 1:].tolist()  # drop id column, keep features
        for _, group in X.groupby(id_col)
    ]

    # Pad feature sequences
    X_padded = pad_sequences(
        X_sequences,
        sequence_length=sequence_length,
        feature_length=feature_length,
        padding_value=padding_value,
    )

    # Handle targets if available
    if target_col in df.columns:
        y = df[[id_col, target_col]]
        y_sequences = [
            group.values[:, 1:2].tolist()  # keep target as [[value], ...]
            for _, group in y.groupby(id_col)
        ]

        y_padded = pad_target_sequences(
            y_sequences,
            sequence_length=sequence_length,
            padding_value=padding_value,
        )
        y_last = extract_last_target(y_sequences)

        print(
            "Inference X padded shape:",
            X_padded.shape,
            "y padded shape:",
            y_padded.shape,
            "y last shape:",
            y_last.shape,
        )

        if padd_y:
            return X_padded, y_padded, y_last, feature_cols
        else:
            return X_padded, y_last, feature_cols
    else:
        # No targets in df (pure prediction scenario)
        print("Inference X padded shape:", X_padded.shape, "no targets found in df.")
        return X_padded, None, feature_cols

def make_sequences(X_train, y_train, X_test, y_test, X_val, y_val, id_col):
    """
    Converts flat feature and target dataframes into sequences based on customer IDs.
    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature dataframe.
    y_train : pd.DataFrame
        Training target dataframe.
    X_test : pd.DataFrame
        Test feature dataframe.
    y_test : pd.DataFrame
        Test target dataframe.
    X_val : pd.DataFrame
        Validation feature dataframe.
    y_val : pd.DataFrame
        Validation target dataframe.
    id_col : str
        Name of the ID column.
    Returns
    -------
    tuple
        X_train_sequences, y_train_sequences, X_test_sequences, y_test_sequences, X_val_sequences, y_val_sequences lists.
    """
    # Sort columns to ensure consistent order (optional but good practice)
    # But mainly we must drop id_col by Name
    
    def _extract_seqs(df, id_col, is_target=False):
        # Determine columns to keep: all except id_col
        keep_cols = [c for c in df.columns if c != id_col]
        
        # If target, we expect exactly 1 column remaining usually
        # But let's just use keep_cols
        
        seqs = []
        # Groupby preserves order of rows if sort=False/True logic aligns, but we sorted before split
        # Note: df is already sorted by [id, time] before split.
        # But split might shuffle IDs? No, split shuffles IDs but keeps rows for an ID together? 
        # Actually train_test_split subsets using .isin(), so order within ID is preserved if original was sorted.
        # Original df was sorted. X_train etc are subset views.
        
        for _, group in df.groupby(id_col, sort=False): 
             # Explicitly select columns to ensure ID is removed regardless of position
             vals = group[keep_cols].values.tolist()
             seqs.append(vals)
        return seqs

    X_train_sequences = _extract_seqs(X_train, id_col)
    X_val_sequences = _extract_seqs(X_val, id_col)
    X_test_sequences = _extract_seqs(X_test, id_col)

    y_train_sequences = _extract_seqs(y_train, id_col, is_target=True)
    y_val_sequences = _extract_seqs(y_val, id_col, is_target=True)
    y_test_sequences = _extract_seqs(y_test, id_col, is_target=True)
     
    return (
        X_train_sequences, y_train_sequences, X_test_sequences, y_test_sequences, X_val_sequences, y_val_sequences
    )
    
def pad_sequences(sequences, sequence_length=13, feature_length=33, padding_value=-100.0):
    """
    Pad sequences to a fixed length.
    ...
    Returns
    -------
    np.ndarray
        Padded sequences as a NumPy array.
    """
    sequences_out = deepcopy(sequences)
    for i in range(len(sequences_out)):
        max_positive_length = max(sequence_length or len(sequences_out[i]), 0)
        padding_length = max(
            (sequence_length or len(sequences_out[i])) - len(sequences_out[i]), 0
        )

        sequences_out[i] = (
            [
                [padding_value for _ in range(feature_length)]
                for _ in range(padding_length)
            ]
            + sequences_out[i]
        )[-max_positive_length:]

    return np.array(sequences_out) # Convert to np.array for model input

def pad_target_sequences(sequences, sequence_length=13, padding_value=-100.0):
    """
    Pad target sequences to a fixed length.
    
    Parameters
    ----------
    sequences : list
        List of target sequences, where each sequence is a list of [target_value] lists.
    sequence_length : int
        Length to pad/truncate sequences to.
    padding_value : float
        Value used for padding.
    
    Returns
    -------
    np.ndarray
        Padded target sequences as NumPy array with shape (n_samples, sequence_length, 1).
    """
    sequences_out = deepcopy(sequences)
    for i in range(len(sequences_out)):
        max_positive_length = max(sequence_length or len(sequences_out[i]), 0)
        padding_length = max(
            (sequence_length or len(sequences_out[i])) - len(sequences_out[i]), 0
        )
        
        sequences_out[i] = (
            [
                [padding_value]
                for _ in range(padding_length)
            ]
            + sequences_out[i]
        )[-max_positive_length:]
    
    return np.array(sequences_out)

def extract_last_target(y_sequences):
    """
    Extract the last target value from each sequence.
    
    Parameters
    ----------
    y_sequences : list
        List of target sequences.
    
    Returns
    -------
    np.ndarray
        Array of last target values with shape (n_samples,).
    """
    y_last = np.array([seq[-1][0] for seq in y_sequences])
    return y_last

def process_input_df_temporal(
    df,
    target_col="Default Flag",
    id_col="id",
    time_col="time_series",
):
    """
    Convert a preprocessed (already normalized + explicitly padded) long-form temporal dataframe
    into fixed-length model input arrays.

    Assumptions:
    - One row per (id, time)
    - Values already normalized
    - Explicit pre-padding (earliest timesteps padded, last timestep real)
    - All ids have the same number of timesteps (asserted)
    - Features = all columns except id_col, time_col, target_col

    Returns:
    - X: np.ndarray of shape (N, T, F)
    - y_last: np.ndarray of shape (N,) or None
    - feature_cols: list of feature names in correct order
    - ids: list of entity ids in same order as X
    """
    if df is None or len(df) == 0:
        raise ValueError("process_input_df_temporal: input df is empty.")

    if id_col not in df.columns or time_col not in df.columns:
        raise ValueError(
            f"process_input_df_temporal: df must contain '{id_col}' and '{time_col}'."
        )

    df = df.copy()

    # Sort by id and time (same behavior as before)
    df[time_col] = pd.to_datetime(df[time_col], errors="raise")
    df = df.sort_values(by=[id_col, time_col], kind="mergesort")

    # Determine feature columns
    excluded = {id_col, time_col}
    has_target = target_col in df.columns
    if has_target:
        excluded.add(target_col)

    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError(
            f"process_input_df_temporal: no feature columns found after excluding {excluded}."
        )

    grouped = df.groupby(id_col, sort=False)

    # Assert equal sequence length for all ids
    lengths = grouped.size()
    T = lengths.iloc[0]
    if not (lengths == T).all():
        bad = lengths[lengths != T].to_dict()
        raise AssertionError(
            "process_input_df_temporal: not all ids have the same number of timesteps. "
            f"Expected {T}, got mismatches: {bad}"
        )

    X_list = []
    y_last_list = []
    ids = []

    for entity_id, g in grouped:
        ids.append(entity_id)

        # Features
        x_seq = g[feature_cols].to_numpy(dtype=np.float32, copy=False)
        X_list.append(x_seq)

        # Target (last timestep is real because of pre-padding)
        if has_target:
            y_last_list.append(g[target_col].iloc[-1])

    X = np.stack(X_list, axis=0)
    y_last = np.array(y_last_list, dtype=np.float32) if has_target else None

    return X, y_last, feature_cols, ids

def process_input_df_tabular(   
    df,
    target_col="Default Flag"
):
    if df is None or len(df) == 0:
        raise ValueError("process_input_df_tabular: input df is empty.")

    if target_col not in df.columns:
        raise ValueError(
            f"process_input_df_tabular: df must contain '{target_col}'."
        )

    df = df.copy()

    # Determine feature columns
    excluded = {target_col}

    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        raise ValueError(
            f"process_input_df_tabular: no feature columns found after excluding {excluded}."
        )

    X = df[feature_cols].values
    y = df[target_col].values
    print(f"Processed tabular data: X shape {X.shape}, y shape {y.shape}")

    return X, y, feature_cols


def process_input_df_forecasting(df, window_size=96, feature_cols=None, target_col=None):
    """
    Process a simple 2D time series DataFrame for forecasting models (like Darts N-BEATS).
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame where rows are timesteps and columns are features.
        No id_col or time_col needed - just sequential timesteps.
    target_col : str, optional
        Name of target column to separate. If None, all columns are features.
    
    Returns
    -------
    tuple
        (X_values, y_values, feature_cols) where:
        - X_values: np.ndarray of shape (timesteps, features)
        - y_values: np.ndarray of shape (timesteps,) if target_col specified, else None
        - feature_cols: list of feature column names
    """
    if df is None or len(df) == 0:
        raise ValueError("process_input_df_forecasting: input df is empty.")
    
    df = df.copy()
    
    # For forecasting, use ALL columns including target
    if feature_cols is None:
        feature_cols = list(df.columns)
    #X_values = df.values  # All columns
    num_samples = len(df) - window_size + 1
    num_features = df.shape[1]
    
    X = np.zeros((num_samples, num_features, window_size))
    
    for i in range(num_samples):
        X[i] = df.values[i:i+window_size].T  # (features, timesteps)
    
    print(f"Processed forecasting data: X shape {X.shape}")
    print(f"Time series length: {X.shape[0]} timesteps, {X.shape[1]} features (including target)")
    
    return X, None, feature_cols



if __name__ == "__main__":
    data = build_evaluation_data("./data/Processed Datasets", None)
    X_train, y_train, X_test, y_test, X_val, y_val, scaler, feature_cols = preprocess_sequences(data, scale_excluded_columns=SCALE_EXCLUDED_COLS)

