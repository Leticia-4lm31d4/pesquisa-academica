# Etapa 1 — Steel Plates Faults: ficha e proposta

## Escolha do conjunto e situação da proposta

Steel Plates Faults não está entre Iris, Wine, Adult e Breast Cancer, que a seção 2 manda evitar, nem na lista de bases escolhidas pelos outros grupos enviada nesta conversa. A disponibilidade atual depende do registro no AVA e da validação do professor. A recomendação anterior de Wine foi incorreta e está descartada.

## Ficha — Anexo A

### Nome do conjunto e endereço na UCI
Steel Plates Faults — https://archive.ics.uci.edu/dataset/198/steel+plates+faults (UCI 198).

### DOI
10.24432/C5J88N — https://doi.org/10.24432/C5J88N

### Licença
Creative Commons Attribution 4.0 International (CC BY 4.0), com atribuição da fonte.

### Citação sugerida na página
Buscema, M., Terzi, S., & Tastle, W. (2010). Steel Plates Faults [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J88N.

### Tarefa e variável-alvo
Classificação multiclasse de defeitos em chapas de aço. Classes: Pastry, Z_Scratch, K_Scratch, Stains, Dirtiness, Bumps e Other_Faults. O arquivo contém sete colunas indicadoras de alvo. A análise confirmou exatamente uma classe ativa por registro, permitindo convertê-las em um único rótulo categórico. Nenhuma coluna de alvo será usada como preditor.

### Número de instâncias e de atributos
1.941 instâncias e 27 preditores. O CSV tem 34 colunas: 27 preditores e sete indicadores de classe. Após converter o alvo, a tabela de trabalho tem 28 colunas. Nenhuma linha foi removida.

### Tipos de atributos
Os metadados classificam 14 preditores como inteiros e 13 como contínuos. TypeOfSteel_A300 e TypeOfSteel_A400 são indicadores binários do tipo de aço. Os demais descrevem posições, áreas, perímetros, espessura, luminosidade e índices geométricos. O alvo convertido é categórico.

### Valores ausentes e tratamento
Foram encontrados zero valores ausentes nas 34 colunas, em concordância com a UCI. Não é necessária imputação nesta versão. Não há preditores constantes nem colunas de preditores idênticas.

### Desbalanceamento de classes

| Classe | Quantidade | Percentual |
| --- | ---: | ---: |
| Other_Faults | 673 | 34,67% |
| Bumps | 402 | 20,71% |
| K_Scratch | 391 | 20,14% |
| Z_Scratch | 190 | 9,79% |
| Pastry | 158 | 8,14% |
| Stains | 72 | 3,71% |
| Dirtiness | 55 | 2,83% |

A razão entre maior e menor classe é 12,24. Usar F1 macro para atribuir peso igual às classes e divisões estratificadas para preservar aproximadamente suas proporções. Acurácia isolada pode ocultar desempenho baixo nas classes menores.

### Vieses, limitações e problemas de qualidade conhecidos
Foram encontrados zero registros completos duplicados, zero vetores de preditores repetidos e zero conflitos de classe para preditores idênticos. Há cinco pares com |r de Pearson| ≥ 0,95. TypeOfSteel_A300 e TypeOfSteel_A400 são complementares (r ≈ −1); ausência de colunas idênticas não implica ausência de redundância. Y_Minimum e Y_Maximum têm correlação próxima de 1. Há escalas distintas e classes pequenas. Other_Faults pode reunir defeitos heterogêneos.

A documentação pública não descreve suficientemente a amostragem e a separação entre lotes e chapas para assegurar independência entre registros. Uma divisão aleatória estratificada não demonstra generalização para novas fábricas, lotes ou equipamentos. Correlação e valores extremos não justificam exclusão automática.

## Origem e coleta

A UCI disponibiliza a base desde 2010 para reconhecimento automático de padrões de defeitos em chapas de aço. Os registros contêm descritores numéricos e rótulos. O experimento não usará imagens como entrada nem realizará nova coleta. A página não detalha suficientemente equipamentos, fábrica e protocolo de aquisição para afirmar esses aspectos.

## Justificativa da escolha

A base permite manter a comparação entre KNN com e sem padronização. Seus preditores têm escalas diferentes, e o desbalanceamento motiva o uso de F1 macro. O enunciado permite pesquisa didática sem contribuição inédita. A melhora esperada precisa ser testada.

## Pergunta de pesquisa

Como a padronização dos preditores afeta o F1 macro do KNN de cinco vizinhos na classificação dos sete tipos de defeitos da base Steel Plates Faults?

## Objetivo proposto para discussão

Avaliar o efeito da padronização dos atributos por média e desvio padrão no desempenho de um classificador KNN de cinco vizinhos para as sete classes da base Steel Plates Faults, comparando o F1 macro das condições com e sem padronização sob as mesmas divisões estratificadas de treino e teste.

## Hipótese proposta para discussão

A condição com atributos padronizados apresenta F1 macro médio maior que a condição com atributos originais, pois a distância euclidiana do KNN é sensível às diferenças de escala. A padronização também modifica o peso dos indicadores binários; o efeito será avaliado para o conjunto dos 27 preditores. A hipótese ainda não foi testada.

## Plano experimental proposto

- Fator: sem padronização versus StandardScaler aplicado aos 27 preditores, inclusive os binários. Manter k=5, distância euclidiana e pesos uniformes.
- Métrica principal: F1 macro. Apoio: acurácia, F1 por classe e matriz de confusão.
- Reservar 20% dos registros (389 amostras) em divisão estratificada com semente 42 para avaliação final. Usar os 1.552 restantes no desenvolvimento.
- No desenvolvimento, usar validação cruzada estratificada de cinco partes e cinco repetições, com semente 42 e as mesmas partições nas duas condições.
- Ajustar o padronizador exclusivamente no treino de cada partição, dentro de pipeline. Nunca usar validação ou teste para calcular média e desvio padrão.
- Manter os preditores correlacionados em ambas as condições para isolar o fator estudado. Não acrescentar seleção de atributos, reamostragem ou busca de hiperparâmetros ao experimento principal.
- Apresentar média, variância e diferenças pareadas de F1 macro. Definir com o professor uma comparação estatística que considere a dependência entre os 25 escores; não tratá-los como experimentos independentes.
- Consultar trabalhos relacionados. Não afirmar melhora, significância ou generalização antes dos resultados.

## Evidências e reprodução

O notebook `01_exploracao_steel_plates_faults.ipynb` foi recriado e executado integralmente. Contém verificações do alvo, qualidade dos dados, estatísticas descritivas, desbalanceamento, correlações, valores extremos pela regra IQR e gráficos de escalas. Os resultados são exploratórios; nenhum classificador foi treinado e a hipótese permanece não testada.

O script `preparar_etapa1.py` reproduz as tabelas e figuras. `gerar_materiais.py` reconstrói e executa o notebook e gera a ficha Word. O ambiente efetivamente usado está em `resultados/ambiente.json`. A comparação online via `ucimlrepo` fica registrada na saída do notebook; a cópia local é preservada para reprodução.

Hash SHA-256 do CSV: `883ed09b2a46fcde7144dd173092c645aacb45499dea703d00228d3ddc3c60de`.

As sinalizações de valores extremos não motivaram remoção ou transformação de linhas. A análise utiliza todos os 1.941 registros. O protocolo de modelagem descrito acima é uma proposta para a próxima etapa, não um experimento já executado.

## Texto para registro do objetivo no AVA

Avaliar o efeito da padronização dos 27 preditores da base Steel Plates Faults no F1 macro de um classificador KNN de cinco vizinhos, comparando as condições com e sem padronização nas mesmas partições estratificadas, com distância euclidiana e pesos uniformes.

## Pendências administrativas

- Confirmar a disponibilidade do conjunto e a aprovação do objetivo com o professor.
- Registrar integrantes e identificação da turma no documento de entrega.
- Submeter a ficha e o objetivo no AVA; esta preparação não realiza a submissão.

## Fontes

- Enunciado: instrucoes da etapa 1.
- Fontes online consultadas em 09/11/2026.
- Registro, citação e licença: https://archive.ics.uci.edu/dataset/198/steel+plates+faults
- DOI: https://doi.org/10.24432/C5J88N
- Metadados: https://archive.ics.uci.edu/api/dataset?id=198
- Dados: https://archive.ics.uci.edu/static/public/198/data.csv
- Efeito da escala: https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html
