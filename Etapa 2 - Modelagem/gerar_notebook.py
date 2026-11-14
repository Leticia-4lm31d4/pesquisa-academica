"""Cria e executa o notebook de modelagem sem alterar a exploração da etapa 1."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# KNN com e sem padronização — Steel Plates Faults

Comparação executável do protocolo de `Etapa 1 - Steel Plates Faults/02_ficha_e_proposta.md`.
Este material foi implementado com assistência de IA e deve ser revisado e compreendido
pelos integrantes; não constitui declaração de autoria dos estudantes nem texto do artigo.

Execute todas as células em ordem. O notebook usa a cópia local original, sem rede.
**Desenho fixado antes da execução:** teste estratificado de 20%, semente 42;
desenvolvimento com 5 partes × 5 repetições estratificadas; KNN k=5,
distância euclidiana, pesos uniformes; padronização de todos os 27 preditores.
Sem busca de parâmetros, SMOTE, seleção de atributos ou exclusão de registros.

Os resultados de desenvolvimento e teste são exportados separadamente. O teste final
não é usado nas decisões do desenvolvimento. Não mudar o protocolo após examinar o teste.
""")
md("## 1. Ambiente e configuração")
code(r'''
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

ROOT = Path.cwd()
if not (ROOT / 'gerar_notebook.py').exists():
    ROOT = ROOT / 'Etapa 2 - Modelagem'
assert (ROOT / 'gerar_notebook.py').exists(), 'Execute a partir da pasta de modelagem ou da raiz do projeto.'
OUT = ROOT / 'resultados'
FIG = ROOT / 'figuras'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
SEED, N_SPLITS, N_REPEATS = 42, 5, 5
CONDICOES = ['sem_padronizacao', 'com_padronizacao']
NOMES = {'sem_padronizacao': 'Sem padronização', 'com_padronizacao': 'Com padronização'}
pacotes = ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib', 'nbformat', 'nbclient', 'ipykernel', 'threadpoolctl']
ambiente = {
    'execucao_utc': datetime.now(timezone.utc).isoformat(),
    'python': platform.python_version(), 'executavel': sys.executable,
    'plataforma': platform.platform(), 'pacotes': {p: version(p) for p in pacotes},
}
(OUT / 'ambiente.json').write_text(json.dumps(ambiente, ensure_ascii=False, indent=2), encoding='utf-8')
(ROOT / 'requirements.txt').write_text('\n'.join(f'{p}=={version(p)}' for p in pacotes) + '\n', encoding='utf-8')
display(pd.Series(ambiente['pacotes'], name='versao'))
''')
md("""
## 2. Dados e verificações

Fonte: Buscema, M.; Terzi, S.; Tastle, W. (2010). *Steel Plates Faults*.
UCI Machine Learning Repository. https://doi.org/10.24432/C5J88N. Licença CC BY 4.0.
Os nomes das classes seguem as colunas do CSV, incluindo `K_Scratch`.
O identificador `id_linha` é o índice de linha com base zero no CSV, não um identificador industrial.
""")
code(r'''
BASE = ROOT.parent / 'Etapa 1 - Steel Plates Faults' / 'dados'
arquivo = BASE / 'steel_plates_faults_original.csv'
sha = hashlib.sha256(arquivo.read_bytes()).hexdigest()
assert sha == '883ed09b2a46fcde7144dd173092c645aacb45499dea703d00228d3ddc3c60de'
meta = json.loads((BASE / 'metadados_uci.json').read_text(encoding='utf-8'))['data']
df = pd.read_csv(arquivo)
preditores = [v['name'] for v in meta['variables'] if v['role'] == 'Feature']
CLASSES = meta['target_col']
X = df[preditores].copy()
indicadores = df[CLASSES]
assert df.shape == (1941, 34) and X.shape == (1941, 27)
assert set(preditores).isdisjoint(CLASSES)
assert indicadores.isin([0, 1]).all().all() and indicadores.sum(axis=1).eq(1).all()
assert not df.isna().any().any() and np.isfinite(X.to_numpy()).all()
assert not df.duplicated().any() and not X.duplicated().any()
y = indicadores.idxmax(axis=1).rename('classe')
assert set(y) == set(CLASSES)
print('SHA-256:', sha)
print('Registros:', len(X), '| Preditores:', len(preditores), '| Classes:', len(CLASSES))
display(y.value_counts().reindex(CLASSES).to_frame('total'))
''')
md("""
## 3. Partições estratificadas fixas

A lista de 25 partições é materializada uma única vez e reutilizada nas duas condições.
As verificações comprovam ausência de interseção com o teste final e cobertura da validação
uma vez por registro em cada repetição. Todos os índices são exportados antes do treinamento.
""")
code(r'''
ids_dev, ids_teste = train_test_split(
    X.index.to_numpy(), test_size=0.20, stratify=y, random_state=SEED)
assert len(ids_dev) == 1552 and len(ids_teste) == 389
assert set(ids_dev).isdisjoint(ids_teste)
assert set(ids_dev) | set(ids_teste) == set(X.index)
X_dev, y_dev = X.loc[ids_dev], y.loc[ids_dev]
X_teste, y_teste = X.loc[ids_teste], y.loc[ids_teste]
cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
particoes = list(cv.split(X_dev, y_dev))
manifesto = {
    'sha256_csv': sha, 'semente': SEED, 'n_splits': N_SPLITS, 'n_repeats': N_REPEATS,
    'ids_desenvolvimento': ids_dev.tolist(), 'ids_teste_final': ids_teste.tolist(),
    'particoes': [],
}
for i, (tr, va) in enumerate(particoes):
    treino_ids, validacao_ids = ids_dev[tr], ids_dev[va]
    assert set(treino_ids).isdisjoint(validacao_ids)
    assert set(treino_ids).isdisjoint(ids_teste) and set(validacao_ids).isdisjoint(ids_teste)
    assert set(y_dev.iloc[tr]) == set(CLASSES) == set(y_dev.iloc[va])
    manifesto['particoes'].append({
        'avaliacao': i + 1, 'repeticao': i // N_SPLITS + 1, 'parte': i % N_SPLITS + 1,
        'ids_treino': treino_ids.tolist(), 'ids_validacao': validacao_ids.tolist(),
    })
for r in range(N_REPEATS):
    cobertura = np.concatenate([ids_dev[va] for _, va in particoes[r*N_SPLITS:(r+1)*N_SPLITS]])
    assert np.array_equal(np.sort(cobertura), np.sort(ids_dev))
(OUT / 'particoes.json').write_text(json.dumps(manifesto, indent=2), encoding='utf-8')
distribuicao = pd.concat({
    'total': y.value_counts(), 'desenvolvimento': y_dev.value_counts(), 'teste_final': y_teste.value_counts()
}, axis=1).reindex(CLASSES).astype(int)
distribuicao.to_csv(OUT / 'distribuicao_particoes.csv', index_label='classe')
display(distribuicao)
''')
md("""
## 4. Modelos e validação cruzada pareada

O StandardScaler usa `ddof=0` e é ajustado apenas no treino de cada partição, inclusive
para os indicadores binários. Os dois pipelines usam o mesmo KNN. `algorithm='brute'`
explicita a busca exata; não há ajuste de hiperparâmetros. Um limite de uma thread
reduz diferenças numéricas e excesso de threads neste conjunto pequeno.
F1 usa todas as sete classes, `average='macro'` e `zero_division=0`.
As entradas são convertidas em arrays NumPy contíguos de ponto flutuante para
compatibilidade com o scikit-learn 1.3.0; os valores e a ordem dos atributos são preservados.
""")
code(r'''
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='uniform', algorithm='brute', n_jobs=1)
modelos = {
    'sem_padronizacao': Pipeline([('escala', 'passthrough'), ('knn', clone(knn))]),
    'com_padronizacao': Pipeline([('escala', StandardScaler()), ('knn', clone(knn))]),
}
configuracao = {
    'semente': SEED, 'teste_fracao': 0.2, 'n_splits': N_SPLITS, 'n_repeats': N_REPEATS,
    'knn': knn.get_params(), 'preditores': preditores, 'classes': CLASSES,
    'standard_scaler': StandardScaler().get_params(), 'zero_division': 0,
    'variancia_ddof': 1, 'threads': 1,
    'estatistica_suplementar': {
        'metodo': 't corrigido de Nadeau-Bengio, aproximado',
        'alternativa': 'bilateral', 'alpha': 0.05,
        'status': 'exploratoria; validar com professor; nao pre-registrada',
    },
}
(OUT / 'configuracao.json').write_text(json.dumps(configuracao, ensure_ascii=False, indent=2), encoding='utf-8')
escores, predicoes_cv, auditoria = [], [], []
for i, (tr, va) in enumerate(particoes):
    for condicao, modelo in modelos.items():
        estimador = clone(modelo)
        with threadpool_limits(limits=1):
            estimador.fit(np.ascontiguousarray(X_dev.iloc[tr], dtype=float), y_dev.iloc[tr])
            pred = estimador.predict(np.ascontiguousarray(X_dev.iloc[va], dtype=float))
        if condicao == 'com_padronizacao':
            escala = estimador.named_steps['escala']
            np.testing.assert_allclose(escala.mean_, X_dev.iloc[tr].mean().to_numpy(), rtol=1e-12)
            np.testing.assert_allclose(escala.var_, X_dev.iloc[tr].var(ddof=0).to_numpy(), rtol=1e-12)
            assert escala.n_samples_seen_ == len(tr)
            for atributo, media, variancia in zip(preditores, escala.mean_, escala.var_):
                auditoria.append({'avaliacao': i+1, 'atributo': atributo, 'n_treino': len(tr),
                                  'media_treino': media, 'variancia_treino_ddof0': variancia})
        escores.append({
            'avaliacao': i+1, 'repeticao': i // N_SPLITS+1, 'parte': i % N_SPLITS+1,
            'condicao': condicao, 'n_treino': len(tr), 'n_validacao': len(va),
            'f1_macro': f1_score(y_dev.iloc[va], pred, labels=CLASSES, average='macro', zero_division=0),
            'acuracia': accuracy_score(y_dev.iloc[va], pred),
        })
        predicoes_cv.extend({'avaliacao': i+1, 'condicao': condicao, 'id_linha': int(idx),
                             'real': real, 'predita': prevista}
                            for idx, real, prevista in zip(ids_dev[va], y_dev.iloc[va], pred))
    print(f'Avaliação {i+1:02d}/25 concluída nas duas condições.')
escores = pd.DataFrame(escores)
predicoes_cv = pd.DataFrame(predicoes_cv)
assert len(escores) == 50 and len(predicoes_cv) == 2 * len(ids_dev) * N_REPEATS
escores.to_csv(OUT / 'escores_cv.csv', index=False)
predicoes_cv.to_csv(OUT / 'predicoes_cv.csv', index=False)
pd.DataFrame(auditoria).to_csv(OUT / 'auditoria_padronizacao_cv.csv', index=False)
resumo_cv = escores.groupby('condicao').agg(
    f1_macro_media=('f1_macro','mean'), f1_macro_variancia=('f1_macro','var'),
    f1_macro_desvio_padrao=('f1_macro','std'), acuracia_media=('acuracia','mean'),
    n_avaliacoes=('f1_macro','size')).reindex(CONDICOES)
resumo_cv.to_csv(OUT / 'resumo_cv.csv')
pareadas = escores.pivot(index=['avaliacao','repeticao','parte'], columns='condicao', values='f1_macro').reset_index()
pareadas['delta_f1_macro'] = pareadas['com_padronizacao'] - pareadas['sem_padronizacao']
pareadas.to_csv(OUT / 'diferencas_pareadas.csv', index=False)
display(resumo_cv)
display(pareadas)
''')
md(r"""
## 5. Comparação estatística suplementar — exploratória

A proposta original deixou o teste para validação com o professor. Para oferecer uma
análise revisável, aplica-se aqui uma aproximação pelo teste t corrigido de Nadeau e Bengio,
**sem considerar os 25 escores independentes**. O método foi escolhido antes desta execução,
mas não houve pré-registro nem aprovação do professor. Não se trata de inferência definitiva.

Para as diferenças pareadas, usa-se:

\[ SE_{corr}=\sqrt{(1/m+\overline{n_{val}/n_{treino}})s_d^2},\quad t=\bar d/SE_{corr}. \]

São usadas distribuição t com m−1 graus de liberdade, hipótese bilateral H0: diferença
média zero, alfa 0,05 e intervalo aproximado de 95%. A razão treino/validação varia
ligeiramente por arredondamento; usa-se a média das razões validação/treino.
A correção é aproximada, não elimina toda dependência nem resolve possíveis vínculos
entre registros industriais. O intervalo se refere à diferença média no protocolo,
não à previsão de desempenho em novas fábricas. Não há testes adicionais por classe.

Referência de implementação: [exemplo oficial do scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html).
""")
code(r'''
d = pareadas['delta_f1_macro'].to_numpy()
m = len(d)
variancia_d = float(np.var(d, ddof=1))
tamanhos = escores.query("condicao == 'sem_padronizacao'")
razao = float((tamanhos.n_validacao / tamanhos.n_treino).mean())
erro_corrigido = float(np.sqrt((1/m + razao) * variancia_d))
assert erro_corrigido > 0, 'Diferenças constantes exigem tratamento específico do teste.'
estatistica_t = float(d.mean() / erro_corrigido)
p_bilateral = float(2 * student_t.sf(abs(estatistica_t), df=m-1))
margem = float(student_t.ppf(0.975, df=m-1) * erro_corrigido)
estatistica = {
    'status': 'analise exploratoria suplementar; validar com professor',
    'metodo': 't corrigido de Nadeau-Bengio (aproximado)',
    'alternativa': 'bilateral', 'alpha': 0.05, 'n_pares': m, 'graus_liberdade': m-1,
    'delta_medio': float(d.mean()), 'variancia_deltas_ddof1': variancia_d,
    'razao_validacao_treino_media': razao, 'erro_padrao_corrigido': erro_corrigido,
    't': estatistica_t, 'p_bilateral': p_bilateral,
    'ic95_aproximado': [float(d.mean()-margem), float(d.mean()+margem)],
    'particoes_delta_positivo': int((d>0).sum()), 'particoes_delta_negativo': int((d<0).sum()),
    'particoes_empate': int((d==0).sum()),
}
(OUT / 'estatistica_exploratoria.json').write_text(json.dumps(estatistica, ensure_ascii=False, indent=2), encoding='utf-8')
display(pd.Series(estatistica))
''')
md("""
## 6. Teste final reservado

Executado após as comparações no desenvolvimento, sem mudanças de modelos ou parâmetros.
Ambas as condições são avaliadas uma vez no mesmo teste de 389 registros. Não se estima
variância entre repetições a partir desse único teste. A comparação estatística acima usa
somente o desenvolvimento, não mistura estes escores com os 25 escores de validação.
""")
code(r'''
metricas_teste, por_classe, predicoes_teste, matrizes = [], [], [], {}
for condicao, modelo in modelos.items():
    estimador = clone(modelo)
    with threadpool_limits(limits=1):
        estimador.fit(np.ascontiguousarray(X_dev, dtype=float), y_dev)
        pred = estimador.predict(np.ascontiguousarray(X_teste, dtype=float))
    if condicao == 'com_padronizacao':
        escala = estimador.named_steps['escala']
        assert escala.n_samples_seen_ == len(ids_dev)
        np.testing.assert_allclose(escala.mean_, X_dev.mean().to_numpy(), rtol=1e-12)
        np.testing.assert_allclose(escala.var_, X_dev.var(ddof=0).to_numpy(), rtol=1e-12)
        pd.DataFrame({'atributo': preditores, 'media': escala.mean_, 'variancia_ddof0': escala.var_,
                      'escala': escala.scale_}).to_csv(OUT / 'padronizador_final.csv', index=False)
    metricas_teste.append({'condicao': condicao, 'n_treino': len(ids_dev), 'n_teste': len(ids_teste),
        'f1_macro': f1_score(y_teste, pred, labels=CLASSES, average='macro', zero_division=0),
        'acuracia': accuracy_score(y_teste, pred)})
    rel = classification_report(y_teste, pred, labels=CLASSES, output_dict=True, zero_division=0)
    for classe in CLASSES:
        por_classe.append({'condicao': condicao, 'classe': classe, **rel[classe]})
    cm = confusion_matrix(y_teste, pred, labels=CLASSES)
    assert cm.sum() == len(ids_teste)
    matrizes[condicao] = cm
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / f'matriz_confusao_{condicao}.csv', index_label='real_predita')
    predicoes_teste.extend({'condicao': condicao, 'id_linha': int(idx), 'real': real, 'predita': prevista}
                           for idx, real, prevista in zip(ids_teste, y_teste, pred))
metricas_teste = pd.DataFrame(metricas_teste).set_index('condicao').reindex(CONDICOES)
por_classe = pd.DataFrame(por_classe)
predicoes_teste = pd.DataFrame(predicoes_teste)
metricas_teste.to_csv(OUT / 'metricas_teste_final.csv')
por_classe.to_csv(OUT / 'metricas_por_classe_teste.csv', index=False)
predicoes_teste.to_csv(OUT / 'predicoes_teste_final.csv', index=False)
display(metricas_teste)
display(por_classe)
''')
md("## 7. Figuras — desenvolvimento e teste identificados separadamente")
code(r'''
plt.rcParams.update({'figure.dpi': 120, 'font.size': 10})
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for _, linha in pareadas.iterrows():
    axes[0].plot([0,1], [linha[c] for c in CONDICOES], color='#94a3b8', alpha=0.55)
axes[0].scatter([0,1], resumo_cv.f1_macro_media, color=['#64748b','#0f766e'], zorder=3, s=70, label='Média')
axes[0].set_xticks([0,1], [NOMES[c] for c in CONDICOES])
axes[0].set(ylabel='F1 macro', title='Desenvolvimento: 25 avaliações pareadas', ylim=(0,1))
axes[0].legend()
axes[1].bar(pareadas.avaliacao, d, color='#0f766e')
axes[1].axhline(0, color='black', linewidth=0.8)
axes[1].set(xlabel='Avaliação', ylabel='F1 macro padronizado − original', title='Desenvolvimento: diferenças por partição')
fig.tight_layout()
fig.savefig(FIG / '01_comparacao_cv.png', dpi=180)
plt.show()
plt.close(fig)

f1_classes = por_classe.pivot(index='classe', columns='condicao', values='f1-score').reindex(CLASSES)[CONDICOES]
fig, ax = plt.subplots(figsize=(10, 5))
f1_classes.rename(columns=NOMES).plot.bar(ax=ax, color=['#64748b','#0f766e'], rot=25)
ax.set(ylabel='F1', xlabel='Classe', ylim=(0,1), title='Teste final: F1 por classe (389 registros)')
fig.tight_layout()
fig.savefig(FIG / '02_f1_por_classe_teste.png', dpi=180)
plt.show()
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, condicao in zip(axes, CONDICOES):
    cm = matrizes[condicao]
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=max(mat.max() for mat in matrizes.values()))
    ax.set_xticks(range(7), CLASSES, rotation=45, ha='right')
    ax.set_yticks(range(7), CLASSES)
    ax.set(xlabel='Classe predita', ylabel='Classe real', title=NOMES[condicao])
    for i in range(7):
        for j in range(7):
            ax.text(j,i,str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j]>im.norm.vmax/2 else 'black')
fig.suptitle('Teste final: matrizes de confusão — contagens absolutas')
fig.tight_layout()
fig.savefig(FIG / '03_matrizes_confusao_teste.png', dpi=180)
plt.show()
plt.close(fig)
''')
md("""
## 8. Verificação das métricas e síntese para revisão

As métricas são recalculadas a partir das predições exportadas; as matrizes também são
conferidas. São checagens do experimento, não treinamento adicional. A síntese abaixo
é um relatório técnico dos resultados, não a redação do artigo.
""")
code(r'''
for _, registro in escores.iterrows():
    grupo = predicoes_cv[(predicoes_cv.avaliacao == registro.avaliacao) & (predicoes_cv.condicao == registro.condicao)]
    assert len(grupo) == registro.n_validacao
    np.testing.assert_allclose(f1_score(grupo.real, grupo.predita, labels=CLASSES, average='macro', zero_division=0), registro.f1_macro)
    assert set(grupo.id_linha) == set(manifesto['particoes'][int(registro.avaliacao)-1]['ids_validacao'])
for condicao in CONDICOES:
    grupo = predicoes_teste[predicoes_teste.condicao == condicao]
    assert set(grupo.id_linha) == set(ids_teste) and not grupo.id_linha.duplicated().any()
    np.testing.assert_allclose(f1_score(grupo.real, grupo.predita, labels=CLASSES, average='macro', zero_division=0), metricas_teste.loc[condicao,'f1_macro'])
    np.testing.assert_array_equal(confusion_matrix(grupo.real, grupo.predita, labels=CLASSES), matrizes[condicao])

delta_teste = float(metricas_teste.loc['com_padronizacao','f1_macro'] - metricas_teste.loc['sem_padronizacao','f1_macro'])
sintese = {
    'sha256_csv': sha, 'desenvolvimento': resumo_cv.reset_index().to_dict(orient='records'),
    'delta_cv_medio': float(d.mean()), 'delta_teste_final': delta_teste,
    'teste_final': metricas_teste.reset_index().to_dict(orient='records'),
    'estatistica_suplementar': estatistica,
    'verificacoes': {'particoes_sem_intersecao': True, 'mesmas_particoes_nas_condicoes': True,
                    'padronizacao_ajustada_so_no_treino': True, 'metricas_recalculadas_das_predicoes': True},
}
(OUT / 'resumo_execucao.json').write_text(json.dumps(sintese, ensure_ascii=False, indent=2), encoding='utf-8')
linhas = ['# Resultados executados — comparação KNN', '',
          'Relatório técnico gerado pelo notebook; não é texto do artigo.', '',
          '## Desenvolvimento — 5 partes × 5 repetições', '',
          '| Condição | F1 macro médio | Variância amostral | Desvio padrão | Acurácia média |',
          '| --- | ---: | ---: | ---: | ---: |']
for condicao, row in resumo_cv.iterrows():
    linhas.append(f'| {NOMES[condicao]} | {row.f1_macro_media:.6f} | {row.f1_macro_variancia:.8f} | {row.f1_macro_desvio_padrao:.6f} | {row.acuracia_media:.6f} |')
linhas += ['', f'Diferença média pareada (padronizado − original): {d.mean():.6f} ({100*d.mean():.2f} pontos percentuais).',
           f'Partições com diferença positiva: {int((d>0).sum())}/25.', '',
           '## Teste final — 389 registros', '', '| Condição | F1 macro | Acurácia |', '| --- | ---: | ---: |']
for condicao, row in metricas_teste.iterrows():
    linhas.append(f'| {NOMES[condicao]} | {row.f1_macro:.6f} | {row.acuracia:.6f} |')
linhas += ['', f'Diferença no teste final: {delta_teste:.6f} ({100*delta_teste:.2f} pontos percentuais).', '',
           '## Estatística suplementar exploratória', '',
           f'Teste t corrigido aproximado, bilateral: t={estatistica_t:.6f}; gl={m-1}; p={p_bilateral:.6g}.',
           f'IC aproximado de 95% da diferença média: [{d.mean()-margem:.6f}, {d.mean()+margem:.6f}].',
           'A escolha do teste permanece sujeita à validação com o professor. A correção não torna os folds independentes.', '',
           '## Limites e rastreabilidade', '',
           '- Não houve busca de hiperparâmetros, seleção de atributos, SMOTE ou remoção de registros.',
           '- O teste foi reservado durante o desenvolvimento; agora seus resultados já foram consultados. Alterações posteriores devem ser declaradas.',
           '- A unidade é um registro da base; não há identificação suficiente de lotes ou chapas para avaliar transferência industrial.',
           '- Os 25 escores são dependentes; variância é dispersão descritiva entre partições.',
           '- Não foi estimado intervalo de confiança para o único teste final.',
           '- Implementação com assistência de IA; revisar autoria e regras da disciplina antes de utilizar na entrega.',
           '- Versões em resultados/ambiente.json; partições em resultados/particoes.json; métricas e predições em CSV.',
           f'- SHA-256 do CSV: {sha}.', '']
(ROOT / 'RESULTADOS.md').write_text('\n'.join(linhas), encoding='utf-8')
print('\n'.join(linhas))
print('Verificações concluídas: partições, ajuste do padronizador, métricas e matrizes.')
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
path = ROOT / '01_comparacao_knn.ipynb'
nbf.write(nb, path)
print(f'Executando {path}', flush=True)
NotebookClient(nb, timeout=240, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
nbf.validate(nb)
nbf.write(nb, path)
print('Notebook executado e validado. Consulte RESULTADOS.md.', flush=True)
