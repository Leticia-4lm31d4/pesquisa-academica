"""Steel Plates Faults: reproducible exploratory analysis."""
from pathlib import Path
from urllib.request import urlopen
import json
import hashlib
import platform
from importlib.metadata import version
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
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=198)
    pd.concat([dataset.data.features, dataset.data.targets], axis=1).to_csv(arquivo, index=False)
df = pd.read_csv(arquivo)
preditores = [v['name'] for v in meta['variables'] if v['role'] == 'Feature']
alvos = meta['target_col']
X, indicadores = df[preditores], df[alvos]
assert indicadores.isin([0, 1]).all().all()
assert indicadores.sum(axis=1).eq(1).all(), 'Verificar codificação das classes.'
assert len(df) == meta['num_instances']
assert X.shape[1] == meta['num_features']
assert set(preditores).isdisjoint(alvos), 'Vazamento do alvo nos preditores.'
y = indicadores.idxmax(axis=1).rename('classe')
tabela = X.assign(classe=y)
classes = y.value_counts().rename_axis('classe').to_frame('quantidade')
classes['percentual'] = classes.quantidade / len(df) * 100
classes.to_csv(ROOT / 'resultados/distribuicao_classes.csv')
pd.DataFrame(meta['variables']).to_csv(ROOT / 'dados/dicionario_variaveis.csv', index=False)
df.isna().sum().rename('ausentes').to_csv(ROOT / 'resultados/valores_ausentes.csv')
X.agg(['min', 'max', 'mean', 'std']).T.to_csv(ROOT / 'resultados/escalas_atributos.csv')
X.describe().T.to_csv(ROOT / 'resultados/estatisticas_descritivas.csv')
tipos = pd.DataFrame(meta['variables']).query("role == 'Feature'").groupby('type').size()
tipos.rename('quantidade').to_csv(ROOT / 'resultados/tipos_atributos.csv')
q1, q3 = X.quantile(.25), X.quantile(.75)
iqr = q3 - q1
extremos = ((X.lt(q1 - 1.5 * iqr)) | (X.gt(q3 + 1.5 * iqr))).sum()
extremos.rename('quantidade_fora_cercas_iqr').to_csv(ROOT / 'resultados/valores_extremos_iqr.csv')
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
desvios = X.std().sort_values()
fig, ax = plt.subplots(figsize=(10, 8))
desvios.plot.barh(ax=ax, logx=True)
ax.set_xlabel('Desvio padrão amostral na escala original (eixo logarítmico)')
ax.set_title('Diferenças de escala entre os preditores')
fig.tight_layout()
fig.savefig(ROOT / 'figuras/03_escalas.png', dpi=160)
plt.close(fig)
ambiente = {'python': platform.python_version(), 'pacotes': {
    nome: version(nome) for nome in ['pandas', 'matplotlib', 'ucimlrepo', 'nbformat', 'nbclient', 'ipykernel', 'python-docx']}}
(ROOT / 'resultados/ambiente.json').write_text(json.dumps(ambiente, indent=2), encoding='utf-8')
print(json.dumps(resumo, indent=2, ensure_ascii=False))
