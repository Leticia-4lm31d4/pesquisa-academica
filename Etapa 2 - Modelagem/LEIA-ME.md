# Comparação executável — KNN com e sem padronização

O notebook `01_comparacao_knn.ipynb` implementa o protocolo da proposta da etapa 1.
O notebook exploratório original permanece preservado em sua pasta.

## Execução

Em um terminal nesta pasta, utilizando Python 3.10 ou compatível com as versões registradas:

```powershell
python -m pip install -r requirements.txt
python gerar_notebook.py
python verificar_resultados.py
```

O script cria e executa o notebook integralmente. Também é possível abrir o notebook
e executar todas as células em ordem, com o kernel no mesmo ambiente. O diretório
de trabalho pode ser esta pasta ou a raiz do projeto. A execução usa os dados locais,
sem necessidade de baixar novamente a base. O notebook verifica o hash da cópia.

O gerador substitui apenas o notebook e os resultados desta etapa. Uma nova execução
reproduz a mesma avaliação; não representa um novo teste independente.

## Protocolo

- 27 preditores, incluindo os dois indicadores binários de aço; sete classes.
- KNN com cinco vizinhos, distância euclidiana e pesos uniformes nas duas condições.
- Busca exata com `algorithm='brute'`, sem busca de hiperparâmetros.
- Condições: atributos originais versus StandardScaler em todos os preditores.
- Teste final estratificado de 20% (389 registros), semente 42.
- Desenvolvimento com 1.552 registros, validação estratificada de 5 partes × 5 repetições, semente 42.
- Partições idênticas nas duas condições; escalonamento ajustado somente no treino de cada partição.
- F1 macro com sete rótulos explícitos e `zero_division=0`.
- Variância amostral (`ddof=1`) dos escores para descrição; não implica independência.
- Acurácia, F1 por classe e matrizes de confusão como apoio.
- Sem remoção de registros, seleção de atributos, reamostragem ou SMOTE.

## Arquivos para revisão

- `RESULTADOS.md`: relatório técnico com as medições reais; não é texto do artigo.
- `resultados/resumo_execucao.json`: síntese numérica e verificações.
- `resultados/particoes.json`: índices de treino, validação e teste, com base zero no CSV.
- `resultados/configuracao.json` e `resultados/ambiente.json`: parâmetros e versões reais.
- `resultados/escores_cv.csv`, `resumo_cv.csv` e `diferencas_pareadas.csv`: desenvolvimento.
- `resultados/predicoes_cv.csv`: predições de validação; cada registro aparece cinco vezes por condição.
- `resultados/auditoria_padronizacao_cv.csv`: médias e variâncias ajustadas em cada treino.
- `resultados/metricas_teste_final.csv`, `metricas_por_classe_teste.csv` e `predicoes_teste_final.csv`: teste final.
- `resultados/padronizador_final.csv`: transformação estimada nos 1.552 registros de desenvolvimento.
- `resultados/matriz_confusao_*.csv` e `figuras/`: matrizes e gráficos.

Os nomes das classes seguem o CSV utilizado, incluindo `K_Scratch`.
O notebook recalcula as métricas a partir das predições e verifica a separação das partições.
O script `verificar_resultados.py` também recalcula F1 sem usar a função do scikit-learn
e confere as 389 predições de cada condição por distâncias do SciPy e votação independente.
As entradas do modelo são arrays NumPy contíguos, por compatibilidade com o scikit-learn 1.3.0.

## Análise estatística suplementar

A proposta original deixou a escolha do teste para validação com o professor.
Foi incluído um teste t corrigido aproximado de Nadeau e Bengio como análise
**exploratória suplementar**, bilateral, alfa 0,05 e intervalo aproximado de 95%.
A implementação segue a fórmula exposta no exemplo oficial:
https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html

O erro padrão usa a correção `(1/25 + média(n_validação/n_treino)) × variância_das_diferenças`.
São 24 graus de liberdade. A correção considera aproximadamente a dependência;
não a elimina. Não foi aplicado teste t pareado comum aos 25 escores nem inferência
por classe. Este procedimento ainda precisa ser discutido com o professor antes
de se tornar a comparação estatística definitiva do artigo.

## Limitações e autoria

O teste final agora foi observado. Qualquer modificação motivada pelos resultados
deve ser declarada; a mesma partição não passa a ser um teste novo.
A documentação da base não permite controlar vínculos entre lotes ou chapas.
Os resultados não demonstram transferência para novas fábricas ou outros modelos.

Este material foi implementado com assistência de IA a pedido do usuário.
Os integrantes devem revisar o código, compreender as decisões e observar as regras
de autoria da disciplina. Não foi criado texto do artigo nem declaração de autoria.

Fonte dos dados: Buscema, M.; Terzi, S.; Tastle, W. (2010). *Steel Plates Faults*.
UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5J88N. CC BY 4.0.
