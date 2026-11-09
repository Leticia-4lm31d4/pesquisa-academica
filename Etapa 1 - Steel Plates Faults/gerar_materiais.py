"""Gera e executa o notebook e atualiza a ficha em Markdown e Word."""
from pathlib import Path
import json
import re
import nbformat as nbf
from nbclient import NotebookClient
from docx import Document

ROOT = Path(__file__).resolve().parent
source = (ROOT / 'preparar_etapa1.py').read_text(encoding='utf-8')
source = source.replace('ROOT = Path(__file__).resolve().parent', 'ROOT = Path.cwd()')
source = source.replace("matplotlib.use('Agg')", '')
cuts = ["df = pd.read_csv(arquivo)", "classes.to_csv", "corr = X.corr()", "resumo = {", "classes.quantidade.plot.bar", "desvios = X.std()", "ambiente = {"]
parts = []
for cut in cuts:
    before, source = source.split(cut, 1)
    parts.append(before)
    source = cut + source
parts.append(source)
intro = """# Etapa 1 — Exploração da base Steel Plates Faults

Este notebook realiza a caracterização e a análise exploratória; não treina classificadores nem testa a hipótese de desempenho.

**Origem:** [UCI, conjunto 198](https://archive.ics.uci.edu/dataset/198/steel+plates+faults). DOI: [10.24432/C5J88N](https://doi.org/10.24432/C5J88N). Licença CC BY 4.0. Referência: Buscema, M.; Terzi, S.; Tastle, W. *Steel Plates Faults*. UCI Machine Learning Repository, 2010. Consulta: 09/11/2026.

Execute as células na ordem, com o diretório do kernel nesta pasta. Instale `requirements.txt` no ambiente do kernel antes da execução. Os resultados e gráficos são gravados em `resultados/` e `figuras/`.
"""
notes = [
    '## 1. Ambiente e cópia local\nA cópia original é preservada. Na ausência do CSV, a aquisição usa `fetch_ucirepo(id=198)`. O hash registrado identifica os bytes da cópia analisada.',
    '## 2. Preditores e alvo\nAs sete colunas indicadoras são verificadas antes da conversão para um rótulo único. Nenhuma delas entra nos 27 preditores. As dimensões são confrontadas com os metadados da UCI.',
    '## 3. Qualidade, tipos e estatísticas\nSão exportados valores ausentes, escalas, tipos e estatísticas. A regra de 1,5 IQR sinaliza valores extremos para inspeção: não comprova erro e não implica exclusão. Em atributos binários ou discretos, sua interpretação exige cuidado.',
    '## 4. Correlações\nO coeficiente de Pearson mede associação linear. Correlação alta não equivale a colunas idênticas nem justifica remoção automática. Ambos os cenários futuros manterão os mesmos preditores.',
    '## 5. Verificações consolidadas\nDuplicatas completas, vetores de preditores repetidos e conflitos de classe são verificações distintas. O resumo registra também atributos constantes, colunas idênticas e a razão entre maior e menor classe.',
    '## 6. Distribuição das classes e correlações\nOs arquivos PNG são exportados para uso na ficha. A classe agregada Other_Faults deve ser interpretada com cautela.',
    '## 7. Comparação de escalas\nDesvios padrão em escala logarítmica permitem visualizar a heterogeneidade das magnitudes originais. Este gráfico não mede relevância preditiva.',
    '## 8. Ambiente e rastreabilidade\nVersões instaladas e hash do CSV permitem identificar o ambiente e a cópia usados nesta execução.'
]
nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nb.cells = [nbf.v4.new_markdown_cell(intro)]
for note, code in zip(notes, parts):
    nb.cells.extend([nbf.v4.new_markdown_cell(note), nbf.v4.new_code_cell(code.strip())])
nb.cells.extend([
    nbf.v4.new_markdown_cell('## 9. Conferência pela biblioteca oficial\nA execução online confere a cópia local com a base obtida por ucimlrepo. Se a rede estiver indisponível, o notebook continua com o CSV local e registra que a conferência online não ocorreu.'),
    nbf.v4.new_code_cell("""from ucimlrepo import fetch_ucirepo
try:
    oficial = fetch_ucirepo(id=198)
except (ConnectionError, OSError) as erro:
    print('Conferência online indisponível:', type(erro).__name__)
else:
    pd.testing.assert_frame_equal(X, oficial.data.features[preditores], check_dtype=False)
    pd.testing.assert_frame_equal(indicadores, oficial.data.targets[alvos], check_dtype=False)
    print('Conferência ucimlrepo: dados e alvos coincidem com a cópia local.')"""),
    nbf.v4.new_markdown_cell('## 10. Tabelas e gráficos da exploração'),
    nbf.v4.new_code_cell("""from IPython.display import display, Image
display(classes)
display(X.describe().T)
display(pd.DataFrame(resumo['pares_abs_r_ge_095']))
for nome in ['01_classes.png', '02_correlacoes.png', '03_escalas.png']:
    display(Image(filename=str(ROOT / 'figuras' / nome)))"""),
    nbf.v4.new_markdown_cell("""## 11. Interpretação e proposta

A execução confirma 1.941 registros, 27 preditores e sete classes. Não foram encontrados valores ausentes, duplicatas completas, vetores de preditores repetidos ou preditores constantes. A menor classe é Dirtiness (55 registros) e a maior é Other_Faults (673), com razão aproximada de 12,24. Os preditores apresentam escalas heterogêneas e há pares fortemente correlacionados; os indicadores de tipo de aço são complementares.

**Pergunta:** como a padronização afeta o F1 macro do KNN de cinco vizinhos nessa base? **Objetivo:** comparar os atributos originais e padronizados sob as mesmas partições estratificadas. **Hipótese:** a padronização aumenta o F1 macro médio; isso ainda não foi testado. O F1 macro dá o mesmo peso a cada classe.

O experimento posterior deve ajustar o padronizador somente nos dados de treino de cada partição, usando pipeline. Não se padroniza a base completa antes da divisão. A proposta detalhada está em `02_ficha_e_proposta.md`.

Os descritores não são imagens. A documentação consultada não detalha suficientemente lotes, fábrica e protocolo de aquisição para assegurar independência entre registros ou generalização industrial. A análise exploratória não demonstra superioridade do modelo nem causalidade.

**Fundamentação adicional:** [documentação do scikit-learn sobre escala e vizinhos](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html). O exemplo da documentação usa outra base e não constitui resultado para Steel Plates Faults.
""")
])
path = ROOT / '01_exploracao_steel_plates_faults.ipynb'
nbf.write(nb, path)
NotebookClient(nb, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
nbf.validate(nb)
nbf.write(nb, path)

ficha = ROOT / '02_ficha_e_proposta.md'
text = ficha.read_text(encoding='utf-8')
text = text.replace('## Adequação às regras', '## Escolha do conjunto e situação da proposta')
start = text.index('## Evidências e reprodução')
end = text.index('## Fontes', start)
text = text[:start] + '''## Evidências e reprodução

O notebook `01_exploracao_steel_plates_faults.ipynb` foi recriado e executado integralmente. Contém verificações do alvo, qualidade dos dados, estatísticas descritivas, desbalanceamento, correlações, valores extremos pela regra IQR e gráficos de escalas. Os resultados são exploratórios; nenhum classificador foi treinado e a hipótese permanece não testada.

O script `preparar_etapa1.py` reproduz as tabelas e figuras. `gerar_materiais.py` reconstrói e executa o notebook e gera a ficha Word. O ambiente efetivamente usado está em `resultados/ambiente.json`. A comparação online via `ucimlrepo` fica registrada na saída do notebook; a cópia local é preservada para reprodução.

Hash SHA-256 do CSV: `''' + json.loads((ROOT / 'resultados/resumo_analise.json').read_text(encoding='utf-8'))['sha256_csv'] + '''`.

As sinalizações de valores extremos não motivaram remoção ou transformação de linhas. A análise utiliza todos os 1.941 registros. O protocolo de modelagem descrito acima é uma proposta para a próxima etapa, não um experimento já executado.

## Texto para registro do objetivo no AVA

Avaliar o efeito da padronização dos 27 preditores da base Steel Plates Faults no F1 macro de um classificador KNN de cinco vizinhos, comparando as condições com e sem padronização nas mesmas partições estratificadas, com distância euclidiana e pesos uniformes.

## Pendências administrativas

- Confirmar a disponibilidade do conjunto e a aprovação do objetivo com o professor.
- Registrar integrantes e identificação da turma no documento de entrega.
- Submeter a ficha e o objetivo no AVA; esta preparação não realiza a submissão.

''' + text[end:]
ficha.write_text(text, encoding='utf-8')
doc = Document()
for line in text.splitlines():
    if line.startswith('# '):
        doc.add_heading(line[2:], 0)
    elif line.startswith('## '):
        doc.add_heading(line[3:], 1)
    elif line.startswith('### '):
        doc.add_heading(line[4:], 2)
    elif line.startswith('|'):
        if not re.match(r'^\|[\s:|\-]+$', line):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if not table_active:
                table = doc.add_table(rows=0, cols=len(cells))
                table.style = 'Table Grid'
                table_active = True
            for cell, value in zip(table.add_row().cells, cells):
                cell.text = value
        continue
    elif line.strip():
        doc.add_paragraph(line.removeprefix('> ').removeprefix('- '), style='List Bullet' if line.startswith('- ') else None)
    table_active = False
doc.save(ROOT / '02_ficha_e_proposta.docx')
print('Notebook executado e validado; ficha Markdown e Word atualizadas.')
