# Classificação de defeitos em chapas de aço

Pesquisa do Grupo L sobre o efeito da padronização Z-score dos 27 atributos da base Steel Plates Faults no F1 macro de um KNN com cinco vizinhos, distância euclidiana e pesos uniformes.

## Implementação

O [notebook principal](grupo_l_efeito_padronizacao_knn_steel_plates.ipynb) reúne exploração, preparação dos dados, comparação dos modelos, análise estatística, gráficos e auditoria independente das predições. Substitui os dois notebooks anteriores e os scripts de geração e auditoria do experimento.

Com Python 3.10, instale as dependências na raiz do projeto:

```powershell
python -m pip install -r requirements.txt
```

Abra `grupo_l_efeito_padronizacao_knn_steel_plates.ipynb` no VS Code ou Jupyter, selecione esse ambiente como kernel e execute todas as células em ordem. A execução usa o CSV e os metadados locais, sem internet, e atualiza tabelas, figuras e registros de ambiente em `resultados/` e `figuras/`. Não é necessário executar scripts auxiliares. O notebook também localiza a raiz quando iniciado em uma subpasta do projeto.

## Organização

- `grupo_l_efeito_padronizacao_knn_steel_plates.ipynb`: implementação completa e resultados executados.
- `requirements.txt`: dependências da implementação.
- `dados/`: CSV original, metadados da UCI e dicionário de variáveis.
- `resultados/`: partições, predições, métricas, estatística e relatório `RESULTADOS.md`.
- `resultados/exploracao/`: tabelas e registro de ambiente da análise exploratória.
- `figuras/`: todos os gráficos da exploração e da comparação dos modelos.

## Protocolo e resultados

O protocolo utiliza 1.552 registros de desenvolvimento e 389 de teste, com estratificação e semente 42. No desenvolvimento, são realizadas cinco partições e cinco repetições, iguais nas duas condições. O padronizador é ajustado somente no treino de cada avaliação. Não há busca de hiperparâmetros, SMOTE, seleção de atributos ou remoção de registros.

O F1 macro médio na validação é 0,332385 sem padronização e 0,745464 com padronização. No teste, os valores são 0,308973 e 0,741573. A análise suplementar utiliza o teste t corrigido aproximado de Nadeau e Bengio. Os escores da validação não são independentes. O teste já foi consultado: sua reprodução não fornece uma nova avaliação externa.

A auditoria ao final verifica os 50 escores de validação e as 389 predições de cada condição no teste por distâncias e votação independentes. Os resultados não demonstram redução do efeito do desbalanceamento ou transferência para novas fábricas.

Fonte: Buscema, Terzi e Tastle (2010), [Steel Plates Faults, UCI 198](https://doi.org/10.24432/C5J88N), licença CC BY 4.0.

A implementação e os materiais de apoio foram elaborados com assistência de IA; os integrantes devem conferir sua compreensão e as regras de autoria da disciplina.
