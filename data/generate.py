import numpy as np
import pandas as pd
import os

def generate_dataset(n_samples: int = 1500, noise: float = 0.3, random_state: int = 42) -> pd.DataFrame:
    """Ստեղծում է 3D սպիրալաձև տվյալների բազա երկու դասի համար:"""
    np.random.seed(random_state)
    n = n_samples // 2

    # Դաս 0 - Առաջին սպիրալ
    theta = np.linspace(0, 4 * np.pi, n)
    z = np.linspace(0, 10, n)
    r = z  
    
    x0 = r * np.sin(theta) + np.random.normal(0, noise, n)
    y0 = r * np.cos(theta) + np.random.normal(0, noise, n)
    z0 = z + np.random.normal(0, noise, n)
    df0 = pd.DataFrame({'x': x0, 'y': y0, 'z': z0, 'target': 0})

    # Դաս 1 - Երկրորդ սպիրալ (շրջված)
    x1 = -r * np.sin(theta) + np.random.normal(0, noise, n)
    y1 = -r * np.cos(theta) + np.random.normal(0, noise, n)
    z1 = z + np.random.normal(0, noise, n)
    df1 = pd.DataFrame({'x': x1, 'y': y1, 'z': z1, 'target': 1})

    df = pd.concat([df0, df1]).sample(frac=1).reset_index(drop=True)
    return df

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    dataset = generate_dataset()
    dataset.to_csv('data/dataset.csv', index=False)
    print("✅ Տվյալները հաջողությամբ պահպանվել են 'data/dataset.csv' ֆայլում")