# Resultados executados — comparação KNN

Relatório técnico gerado pelo notebook; não é texto do artigo.

## Desenvolvimento — 5 partes × 5 repetições

| Condição | F1 macro médio | Variância amostral | Desvio padrão | Acurácia média |
| --- | ---: | ---: | ---: | ---: |
| Sem padronização | 0.332385 | 0.00078842 | 0.028079 | 0.474741 |
| Com padronização | 0.745464 | 0.00083949 | 0.028974 | 0.731049 |

Diferença média pareada (padronizado − original): 0.413079 (41.31 pontos percentuais).
Partições com diferença positiva: 25/25.

## Teste final — 389 registros

| Condição | F1 macro | Acurácia |
| --- | ---: | ---: |
| Sem padronização | 0.308973 | 0.449871 |
| Com padronização | 0.741573 | 0.727506 |

Diferença no teste final: 0.432600 (43.26 pontos percentuais).

## Estatística suplementar exploratória

Teste t corrigido aproximado, bilateral: t=18.656048; gl=24; p=8.62964e-16.
IC aproximado de 95% da diferença média: [0.367380, 0.458777].
A escolha do teste permanece sujeita à validação com o professor. A correção não torna os folds independentes.

## Limites e rastreabilidade

- Não houve busca de hiperparâmetros, seleção de atributos, SMOTE ou remoção de registros.
- O teste foi reservado durante o desenvolvimento; agora seus resultados já foram consultados. Alterações posteriores devem ser declaradas.
- A unidade é um registro da base; não há identificação suficiente de lotes ou chapas para avaliar transferência industrial.
- Os 25 escores são dependentes; variância é dispersão descritiva entre partições.
- Não foi estimado intervalo de confiança para o único teste final.
- Implementação com assistência de IA; revisar autoria e regras da disciplina antes de utilizar na entrega.
- Versões em resultados/ambiente.json; partições em resultados/particoes.json; métricas e predições em CSV.
- SHA-256 do CSV: 883ed09b2a46fcde7144dd173092c645aacb45499dea703d00228d3ddc3c60de.
