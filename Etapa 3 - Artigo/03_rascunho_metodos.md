# 3. Métodos

O experimento comparou o desempenho de um classificador *k-Nearest Neighbors* (KNN) com cinco vizinhos em duas condições: atributos em suas escalas originais e atributos padronizados por média e desvio padrão. O fator investigado foi a aplicação da padronização, mantendo-se os mesmos registros, atributos, parâmetros do classificador e partições nas duas condições. A medida principal de desempenho foi o F1 macro.

## 3.1 Conjunto de dados e preparação

Foi utilizada a base Steel Plates Faults, disponibilizada por Buscema, Terzi e Tastle (2010) no UCI Machine Learning Repository. O conjunto contém 1.941 registros, 27 atributos preditores e sete classes de defeitos: Pastry, Z_Scratch, K_Scratch, Stains, Dirtiness, Bumps e Other_Faults. Os preditores incluem medidas de posição, área, perímetro, espessura, luminosidade e índices geométricos, além de dois indicadores binários do tipo de aço.

No arquivo utilizado, as classes estavam representadas por sete colunas indicadoras. Após verificar que cada registro apresentava exatamente uma classe ativa, essas colunas foram convertidas em um único rótulo categórico e excluídas dos preditores. Também foram verificadas a presença de valores ausentes, duplicatas completas e repetições dos vetores de atributos. Não foi necessária imputação, e todos os registros foram mantidos.

As duas condições utilizaram os mesmos 27 preditores. Não foram aplicados seleção de atributos, balanceamento das classes ou remoção de valores extremos. Essa decisão preservou a composição dos dados para concentrar a comparação no efeito da padronização.

## 3.2 Condições experimentais

O KNN foi configurado com cinco vizinhos, distância euclidiana e votação com pesos uniformes. A identificação dos vizinhos foi realizada por busca exata, utilizando a opção `algorithm='brute'`. Não houve busca de hiperparâmetros.

Na condição de referência, o classificador recebeu os atributos em suas escalas originais. Na segunda condição, os 27 preditores foram transformados pelo `StandardScaler`, incluindo os indicadores binários do tipo de aço. Para cada atributo j, a transformação foi definida por:

$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j},
$$

em que xᵢⱼ representa o valor do atributo j no registro i, e μⱼ e σⱼ correspondem à média e ao desvio padrão estimados exclusivamente no conjunto de treinamento da respectiva avaliação. O desvio padrão foi calculado com divisor n, conforme a implementação do `StandardScaler`.

A transformação e o classificador foram organizados em um pipeline. Em cada partição, o padronizador foi ajustado no treinamento e aplicado à validação sem novo ajuste. O mesmo procedimento foi utilizado na avaliação final, impedindo o uso de informações do teste na estimação dos parâmetros da transformação.

## 3.3 Protocolo de avaliação

Inicialmente, os dados foram separados em conjuntos de desenvolvimento e teste final por divisão estratificada, com semente aleatória 42. Foram destinados 1.552 registros ao desenvolvimento e 389 ao teste, correspondentes a aproximadamente 80% e 20% da base, respectivamente.

No desenvolvimento, foi aplicada validação cruzada estratificada de cinco partes com cinco repetições, também com semente 42. Em cada avaliação, quatro partes foram utilizadas no treinamento e uma na validação, totalizando 25 avaliações por condição. As partições foram geradas uma única vez e reutilizadas nas duas condições, permitindo comparar seus desempenhos nos mesmos registros de validação.

Após a avaliação de desenvolvimento, cada condição foi ajustada com os 1.552 registros e avaliada no conjunto de teste reservado. Na condição padronizada, os parâmetros da transformação foram recalculados somente com os dados de desenvolvimento. O teste final não foi utilizado para modificar o protocolo ou escolher parâmetros.

## 3.4 Métricas e comparação

A métrica principal foi o F1 macro, calculado pela média aritmética do F1 das sete classes. Para cada classe c, o F1 foi definido por:

$$
F1_c=\frac{2TP_c}{2TP_c+FP_c+FN_c},
$$

em que TP, FP e FN representam verdadeiros positivos, falsos positivos e falsos negativos, respectivamente, considerando a classe c em relação às demais. O F1 macro foi obtido por:

$$
F1_{\mathrm{macro}}=\frac{1}{7}\sum_{c=1}^{7}F1_c.
$$

Essa métrica foi escolhida para atribuir o mesmo peso às classes, independentemente de suas frequências. As sete categorias foram explicitadas no cálculo, e adotou-se valor zero nos casos de denominador nulo. Como medidas complementares, foram calculadas acurácia na validação e no teste final, além de precisão, revocação, F1 por classe e matrizes de confusão no teste final.

Para cada condição, os 25 escores de desenvolvimento foram resumidos pela média, variância amostral e desvio padrão. Também foi calculada, em cada partição, a diferença entre o F1 macro da condição padronizada e o da condição original. Valores positivos indicaram vantagem da padronização naquela avaliação. Os resultados do teste final foram apresentados separadamente dos escores de desenvolvimento.

Como análise suplementar exploratória, foi aplicado um teste t corrigido aproximado de Nadeau e Bengio, bilateral, com nível de significância de 5%. O erro padrão da diferença média foi calculado por:

$$
SE_{\mathrm{corr}}=
\sqrt{
\left(
\frac{1}{m}
+
\overline{\frac{n_{\mathrm{val}}}{n_{\mathrm{treino}}}}
\right)s_d^2
},
$$

em que m = 25, s²_d é a variância amostral das diferenças pareadas e a razão entre os tamanhos de validação e treinamento foi calculada para cada partição e depois promediada. A estatística foi comparada à distribuição t com 24 graus de liberdade, e foi calculado um intervalo aproximado de 95% para a diferença média. A correção considera aproximadamente a dependência decorrente da sobreposição dos conjuntos de treinamento; ela não torna os escores independentes.

## 3.5 Implementação e reprodução

A implementação foi executada em Python 3.10.11, utilizando scikit-learn 1.3.0, NumPy 1.26.4, pandas 2.2.3, SciPy 1.14.1 e Matplotlib 3.9.2. As entradas dos classificadores foram convertidas em arrays NumPy contíguos de ponto flutuante, preservando os valores e a ordem dos atributos. Os cálculos dos modelos foram limitados a uma thread.

Foram registrados os parâmetros, as versões das bibliotecas, os índices das partições, as predições e as métricas. A integridade da cópia dos dados foi verificada por SHA-256. As verificações incluíram a separação entre treinamento, validação e teste, a conferência dos parâmetros do padronizador com os dados de treinamento e o recálculo das métricas a partir das predições. As predições do teste final também foram conferidas por um cálculo independente de distâncias euclidianas e votação.

---

## Notas de revisão — fora do texto do artigo

Este rascunho foi produzido com assistência de IA a pedido do usuário e descreve a execução registrada em [Etapa 2 - Modelagem](<../Etapa 2 - Modelagem/>). Deve ser revisado pelos integrantes conforme as regras de autoria da disciplina.

- Validar com o professor a escolha da análise estatística suplementar antes de fechar a subseção 3.4. O teste foi executado, mas sua adoção no artigo ainda é uma pendência.
- Acrescentar a referência metodológica do teste corrigido. A implementação foi baseada no [exemplo oficial do scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html).
- Incluir na lista de referências a fonte dos dados: Buscema, M.; Terzi, S.; Tastle, W. (2010). *Steel Plates Faults*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5J88N.
- Métodos pode ser apresentado sem gráficos. Uma tabela de configurações ou um fluxograma é opcional. Gráficos de desempenho e matrizes de confusão devem acompanhar Resultados e Análise.
