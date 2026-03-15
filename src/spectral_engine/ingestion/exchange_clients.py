import pandas as pd
import ccxt
import yfinance as yf

def load_csv(uploaded_file) -> pd.DataFrame:
    df = pd.read_csv(uploaded_file)
    df.columns = [c.lower() for c in df.columns]
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    elif 'timestamp' in df.columns:
        df['date'] = pd.to_datetime(df['timestamp'], unit='s')
    else:
        df['date'] = pd.to_datetime(df.index)
    df = df.sort_values('date')
    return df

def fetch_ccxt(symbol: str, exchange_name: str, limit: int = 1000) -> pd.DataFrame:
    exchange = getattr(ccxt, exchange_name)()
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe='1h', limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

def fetch_yfinance(symbol: str, period: str = '60d', interval: str = '1h') -> pd.DataFrame:
    data = yf.download(symbol, period=period, interval=interval)
    data = data.reset_index()
    data.columns = [c.lower() for c in data.columns]
    # Always use 'close' for crypto assets
    if 'close' not in data.columns:
        raise ValueError(f"Downloaded data does not contain 'close' column. Columns: {data.columns}")
    data['date'] = pd.to_datetime(data['datetime'] if 'datetime' in data.columns else data['date'])
    # Only keep relevant columns
    keep_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
    data = data[[c for c in keep_cols if c in data.columns]]
    return data
