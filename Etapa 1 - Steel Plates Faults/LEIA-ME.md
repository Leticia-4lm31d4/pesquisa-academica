# Etapa 1 — Steel Plates Faults

A disponibilidade do conjunto e a aprovação do objetivo dependem do professor e do AVA.

## Materiais

- `01_exploracao_steel_plates_faults.ipynb`: notebook executado com explicações, verificações, tabelas e gráficos.
- `02_ficha_e_proposta.md` e `.docx`: ficha, pergunta, objetivo, hipótese, plano experimental e pendências.
- `preparar_etapa1.py`: reprodução da exploração, sem treinamento de modelos.
- `gerar_materiais.py`: reconstrói e executa o notebook e gera a ficha Word a partir do Markdown.
- `dados/`: CSV original, metadados e dicionário de variáveis.
- `resultados/`: distribuição das classes, ausentes, tipos, estatísticas, escalas, correlações, extremos IQR, resumo e ambiente.
- `figuras/`: distribuição das classes, correlações e comparação das escalas.

## Reprodução

Entre nesta pasta e execute:

```powershell
python -m pip install -r requirements.txt
python preparar_etapa1.py
python gerar_materiais.py
```

Também é possível abrir o notebook no VS Code/Jupyter e executar todas as células em ordem com esta pasta como diretório de trabalho e as dependências instaladas no ambiente do kernel.

Na ausência do CSV, a aquisição usa ucimlrepo. A cópia existente é preservada. O notebook confere os dados locais com fetch_ucirepo(id=198) e registra o resultado. Sem rede, a exploração usa a cópia local. O hash e as versões efetivamente usados ficam em resultados/. A regra IQR apenas sinaliza valores extremos, sem excluir registros.

## Escopo e entrega

A etapa 1 caracteriza o conjunto e propõe o estudo da padronização no F1 macro do KNN com cinco vizinhos. Não há resultado de classificação ou teste da hipótese. O protocolo de modelagem é uma proposta para as etapas seguintes.

Revise a identificação dos integrantes e a aprovação do conjunto/objetivo antes de enviar a ficha e o objetivo no AVA. Nenhuma submissão foi realizada.

Fonte: [UCI — Steel Plates Faults](https://archive.ics.uci.edu/dataset/198/steel+plates+faults), DOI [10.24432/C5J88N](https://doi.org/10.24432/C5J88N), licença CC BY 4.0. Consulta: 09/11/2026.

Material elaborado com apoio de IA.
