
import pandas as pd
import numpy as np

df = pd.DataFrame({
    'Cabang': ['Jakarta', 'Jakarta', 'Jakarta', 'Surabaya', 'Surabaya', 'Bandung', ' '],
    'Kategori': ['Elektronik', 'Elektronik', 'Fashion', 'Elektronik', 'Fashion', 'Fashion', 'Fashion'],
    'Penjualan': [1200, 800, 300, 1500, 400, 700, 1000]
})

print(df)
print('==========================')

# Cleansing
df = df.replace(r'^\s*$', np.nan, regex=True)

df['Cabang'] = df['Cabang'].fillna('unknown').astype('string')

# Group berdasarkan Cabang dan Kategori
ringkasan = df.groupby(['Cabang', 'Kategori']).agg(
    total_omset=('Penjualan', 'sum'),
    rata_rata=('Penjualan', 'mean'),
    jumlah_transaksi=('Penjualan', 'count')
).reset_index()

# Menampilkan hasil
print(ringkasan)
