"""Audita artefatos exportados, sem reajustar classificadores ou modificar resultados."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nbformat
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'resultados'
manifesto = json.loads((OUT / 'particoes.json').read_text(encoding='utf-8'))
config = json.loads((OUT / 'configuracao.json').read_text(encoding='utf-8'))
classes = config['classes']
dados = pd.read_csv(ROOT.parent / 'Etapa 1 - Steel Plates Faults/dados/steel_plates_faults_original.csv')
y = dados[classes].idxmax(axis=1)
escores = pd.read_csv(OUT / 'escores_cv.csv')
cv = pd.read_csv(OUT / 'predicoes_cv.csv')
teste = pd.read_csv(OUT / 'predicoes_teste_final.csv')
metricas = pd.read_csv(OUT / 'metricas_teste_final.csv').set_index('condicao')

def f1_manual(real, predita):
    valores = []
    for classe in classes:
        tp = ((real == classe) & (predita == classe)).sum()
        fp = ((real != classe) & (predita == classe)).sum()
        fn = ((real == classe) & (predita != classe)).sum()
        denominador = 2*tp + fp + fn
        valores.append(2*tp/denominador if denominador else 0)
    return np.mean(valores)

for _, row in escores.iterrows():
    grupo = cv[(cv.avaliacao == row.avaliacao) & (cv.condicao == row.condicao)]
    np.testing.assert_allclose(f1_manual(grupo.real, grupo.predita), row.f1_macro)
    np.testing.assert_array_equal(grupo.real.to_numpy(), y.loc[grupo.id_linha].to_numpy())
    parte = manifesto['particoes'][int(row.avaliacao)-1]
    assert set(grupo.id_linha) == set(parte['ids_validacao'])
    assert set(grupo.id_linha).isdisjoint(manifesto['ids_teste_final'])

# Distâncias diretas do SciPy + votação implementada aqui, independentes do KNN sklearn.
ids_tr, ids_te = manifesto['ids_desenvolvimento'], manifesto['ids_teste_final']
X_tr = dados.loc[ids_tr, config['preditores']].to_numpy(dtype=float)
X_te = dados.loc[ids_te, config['preditores']].to_numpy(dtype=float)
ordem_voto = np.array(sorted(classes))  # desempate por ordem do rótulo, como no sklearn
for condicao in ['sem_padronizacao', 'com_padronizacao']:
    grupo = teste[teste.condicao == condicao].set_index('id_linha').loc[ids_te]
    np.testing.assert_allclose(f1_manual(grupo.real, grupo.predita), metricas.loc[condicao,'f1_macro'])
    a, b = X_tr.copy(), X_te.copy()
    if condicao == 'com_padronizacao':
        escala = pd.read_csv(OUT / 'padronizador_final.csv')
        np.testing.assert_allclose(escala.media, a.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(escala.variancia_ddof0, a.var(axis=0), rtol=1e-12)
        b = (b - a.mean(axis=0)) / a.std(axis=0, ddof=0)
        a = (a - a.mean(axis=0)) / a.std(axis=0, ddof=0)
    distancias = cdist(b, a, metric='euclidean')
    ordem = np.argsort(distancias, axis=1, kind='stable')
    dist_ordenadas = np.take_along_axis(distancias, ordem, axis=1)
    assert np.all(dist_ordenadas[:,4] < dist_ordenadas[:,5]), 'Empate na fronteira do quinto vizinho: revisar.'
    rotulos = y.loc[ids_tr].to_numpy()[ordem[:,:5]]
    votos = np.array([(rotulos == classe).sum(axis=1) for classe in ordem_voto]).T
    pred_manual = ordem_voto[np.argmax(votos, axis=1)]
    np.testing.assert_array_equal(pred_manual, grupo.predita.to_numpy())
    print(condicao, ': 389 predicoes confirmadas por distancias e votacao independentes.')

nb = nbformat.read(ROOT / '01_comparacao_knn.ipynb', as_version=4)
nbformat.validate(nb)
celulas = [c for c in nb.cells if c.cell_type == 'code']
assert all(c.execution_count is not None for c in celulas)
assert not any(o.output_type == 'error' for c in celulas for o in c.outputs)
assert len(list((ROOT / 'figuras').glob('*.png'))) == 3
print(f'Auditoria aprovada: 50 escores CV, teste final e {len(celulas)} celulas executadas sem erros.')
