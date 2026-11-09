"""Exploração de apoio; material gerado com auxílio de IA, não entrega autoral."""
from pathlib import Path
from urllib.request import urlopen
import json
import hashlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
for nome in ['dados', 'resultados', 'figuras']:
    (ROOT / nome).mkdir(exist_ok=True)
meta_path = ROOT / 'dados/metadados_uci.json'
if not meta_path.exists():
    with urlopen('https://archive.ics.uci.edu/api/dataset?id=198', timeout=60) as r:
        meta_path.write_bytes(r.read())
meta = json.loads(meta_path.read_text(encoding='utf-8'))['data']
arquivo = ROOT / 'dados/steel_plates_faults_original.csv'
if not arquivo.exists():
    with urlopen(meta['data_url'], timeout=60) as r:
        arquivo.write_bytes(r.read())
df = pd.read_csv(arquivo)
preditores = [v['name'] for v in meta['variables'] if v['role'] == 'Feature']
alvos = meta['target_col']
X, indicadores = df[preditores], df[alvos]
assert indicadores.isin([0, 1]).all().all()
assert indicadores.sum(axis=1).eq(1).all(), 'Verificar codificação das classes.'
y = indicadores.idxmax(axis=1).rename('classe')
tabela = X.assign(classe=y)
classes = y.value_counts().rename_axis('classe').to_frame('quantidade')
classes['percentual'] = classes.quantidade / len(df) * 100
classes.to_csv(ROOT / 'resultados/distribuicao_classes.csv')
pd.DataFrame(meta['variables']).to_csv(ROOT / 'dados/dicionario_variaveis.csv', index=False)
df.isna().sum().rename('ausentes').to_csv(ROOT / 'resultados/valores_ausentes.csv')
X.agg(['min', 'max', 'mean', 'std']).T.to_csv(ROOT / 'resultados/escalas_atributos.csv')
corr = X.corr()
corr.to_csv(ROOT / 'resultados/correlacoes_pearson.csv')
pares = sorted([{'atributo_1': a, 'atributo_2': b, 'r_pearson': float(corr.loc[a, b])}
                for i,a in enumerate(X) for b in list(X)[i+1:]],
               key=lambda p: abs(p['r_pearson']), reverse=True)
pd.DataFrame(pares).to_csv(ROOT / 'resultados/pares_correlacoes.csv', index=False)
resumo = {
    'n_registros': len(df), 'n_preditores': X.shape[1], 'n_colunas_original': df.shape[1],
    'ausentes_total': int(df.isna().sum().sum()),
    'duplicatas_completas_excedentes': int(tabela.duplicated().sum()),
    'preditores_repetidos_excedentes': int(X.duplicated().sum()),
    'grupos_preditores_classes_conflitantes': int((tabela.groupby(preditores).classe.nunique() > 1).sum()),
    'atributos_constantes': X.columns[X.nunique() <= 1].tolist(),
    'colunas_identicas': [[a,b] for i,a in enumerate(X) for b in list(X)[i+1:] if X[a].equals(X[b])],
    'classes': classes.reset_index().to_dict(orient='records'),
    'razao_maior_menor_classe': float(classes.quantidade.max() / classes.quantidade.min()),
    'pares_abs_r_ge_095': [p for p in pares if abs(p['r_pearson']) >= .95],
    'sha256_csv': hashlib.sha256(arquivo.read_bytes()).hexdigest(),
    'todas_linhas_com_um_unico_alvo': True
}
(ROOT / 'resultados/resumo_analise.json').write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding='utf-8')
classes.quantidade.plot.bar(rot=35, ylabel='Amostras', figsize=(9,5))
plt.tight_layout()
plt.savefig(ROOT / 'figuras/01_classes.png', dpi=160)
plt.close()
fig,ax = plt.subplots(figsize=(12,11))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
ax.set_xticks(range(len(X.columns)), X.columns, rotation=90)
ax.set_yticks(range(len(X.columns)), X.columns)
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(ROOT / 'figuras/02_correlacoes.png', dpi=160)
plt.close(fig)
print(json.dumps(resumo, indent=2, ensure_ascii=False))
