# Pendências dos testes do a36 (Arthur Endlein, nov. 2026)

Material original: `../historico-zips/OpenStereo3_a36_testes.zip`
(`report/spec_para_claude_pt.md` = itens S1–S34 com arquivo:linha, reprodução
e teste de aceitação; `report/relatorio_os3_a36_pt.md` = relatório; `tests/` =
suíte dele, ~570 testes). Os números de linha da especificação são do a36.

## Feito (até 3.0.0a39)

S1, S2, S3, S4, S5, S12 (rotação rápida: contornos na esfera + blit), S13
(densidade rápida e em segundo plano), S14–S17, S26. Da lista P3: Excel
(`core/xlsx.py`, sem openpyxl), notação de quadrante, delimitador/cabeçalho/
planilha na janela de importação, desfazer/refazer, ponto e plano por
autovetor, suavização automática (Diggle & Fisher, Robin & Jowett), plug-in
`openstereo2_import` adotado. Detalhes: `docs/ARQUITETURA.md` 7.11–7.13.

## Feito no 3.0.0a40

S7 (rótulos cardeais no hemisfério superior: projetados pela ponta de cima
em `cardinal_points`), S9 (cone/laço em conjunto oculto não seleciona; aviso
na barra de status), S18 (`SystemExit` de plug-in vira erro do plug-in), S19
(GeoPackage aberto por URI codificada; arquivo inexistente dá erro, sem criar
arquivo vazio), S20 (`unregister_plugin` apaga `DEFAULT_LAYERS` dos tipos do
plug-in), S21, S23 (cone < 0,5° é clique e mantém a seleção), S24 (remover o
único ponto digitalizado remove o conjunto), S25 (Exportar na aba Estatística
salva o relatório HTML), S30, S34 (clique na caixa torna a linha atual).

No 3.0.0a41: convenções documentadas em `docs/CONVENTIONS.md` (ligado do README e da
ARQUITETURA §6), conferidas no código e no OS2 instalado, e fixadas em
`test_documented_conventions`: caimentos negativos rejeitados; R = inversa,
L = sinistral; Kamb = contagem/σ (uniforme = σ); MUD × OS2 (100·Σ/n: igual
para o cone de 1 %, fator 100(1 − e^−k)/k no Fisher); roseta axial soma
200 %; limites laterais por diferença de azimute (o OS2 só desenhava um
círculo menor de raio 90° − L em torno da direção da face).

No 3.0.0a41 também: S27 (ISC: linhas ruins puladas e
listadas numa mensagem, `parse_isc_focal(text, skipped)`; estrito sem
`skipped`; NDK ignora linhas em branco e dá a linha do arquivo nos erros),
S28 (MagIC lido como `utf-8-sig`; `read_magic_tables` lê todas as tabelas de
um arquivo combinado; a importação pergunta qual tabela quando há mais de
uma com dados; `read_magic(path, table)`), S29 (detecção de polaridades usa
`POLARITY_CODES`; coluna só de 1 exige também -1), S22 (seleção destacada nos
círculos máximos quando os polos estão ocultos), S31 (`LayerType.legend`,
`Layer.legend_label`: "(Angelier plot)", "(Hoeppner plot)"), S32 (rótulo do
máximo de densidade abaixo à esquerda e com fundo; medição em três linhas no
canto superior esquerdo, texto completo na barra de status), S33 (planar:
`planar_criterion` "daylight" = envelope, como o Dips, padrão; "face_dip" =
Wyllie & Mah; escolha na janela da análise e em Propriedades).

No 3.0.0a42, lote de P3 pequenos: Mostafa como padrão de
paleotensão (projetos salvos mantêm o método) e nota no relatório de que o
Vavryčuk é para mecanismos focais; aviso grade × largura do kernel
(`project.grid_warning`, na legenda e no relatório); linhas dos planos
nodais nas bolas de praia (botão na aba de mecanismos focais, ligado por
padrão); painéis Camadas/Propriedades com 400 px e combos com lista na
largura total e dica com o texto inteiro; pt_PT (e outra variante sem
arquivo) cai no pt_BR.

No 3.0.0a43: tendência de deslizamento (Morris et al. 1996) no mapa
de tendência da paleotensão (`tendency_kind`, σ3/σ1 efetivo com padrão 0,32
= limite de atrito para μ 0,6, normalizada por Ts máx. ou absoluta) e diedros
contínuos como o OS2 (método `continuous`, eixos exatos pelos autovetores do
tensor somado).

No 3.0.0a44: janelas de família com mais de 180° de
direção (`SetWindow.long_arc`; no arrasto, decide o trend varrido; uma volta
inteira = anel) e interseção por clique em dois círculos máximos (modo
"Intersect great circles"; a linha vai para um conjunto de linhas
digitalizadas). Detalhes: `docs/ARQUITETURA.md` 7.4 e 7.12.

No 3.0.0a45: janela arrastada para longe da rede (teste
do usuário no a44) — soltar além do raio √2 da igual área dava direção 0° e
fora dos eixos descartava a janela; agora as coordenadas vêm do pixel do
evento e o canto para no caimento -89° mantendo a direção.

No 3.0.0a46: taludes com mergulho > 90° na cinemática (face em balanço; `daylights`
e `equivalent_face` em `plugins/kinematics/analysis.py`; mergulho 1–179°, a
condição de "aflorar" é v·n > 0 com n a normal externa da face, igual à regra
antiga para mergulho ≤ 90°) e agrupamento automático em famílias
(`core/clustering.py`: k-médias axial, semente explícita, silhueta para sugerir
k; menu de contexto "Automatic sets (k-means)…" cria um conjunto por família).
Detalhes: `docs/CONVENTIONS.md` (cinemática) e `docs/ARQUITETURA.md`.

No 3.0.0a47: cada família do agrupamento automático ganha uma cor própria (da
paleta, diferente da do conjunto de origem) e os conjuntos de falhas ganham a
camada "Fault poles" (polos dos planos de falha), na rede e em 3D, desligada
por padrão; projetos salvos antes não a têm (abrir o dado de novo a cria).

No 3.0.0a48: sugestão do número de famílias refeita: estatística gap no lugar da silhueta
(pode responder 1; aviso de dados sem orientação preferencial e de guirlanda,
com o eixo β); taxas de acerto medidas no docstring de `core/clustering.py`.

No 3.0.0a49: famílias automáticas por mistura de Watson com fundo uniforme
(EM; início pelos picos de densidade e por k-médias), número sugerido pelo
menor BIC (0 = sem orientação preferencial); as medidas do fundo vão para um
conjunto "Background", com a cor do pai. Taxas de acerto (50 amostras por
caso) no docstring de `core/clustering.py`: 49–50 em 50 em todos os casos
realistas, inclusive família única, família fraca sobre ruído e leituras
arredondadas ao grau.

No 3.0.0a50: k-médias difuso (Hammah & Curran 1998) como segundo método, com conjunto "Ambiguous" para pertinência baixa;
pesos de Terzaghi (linha de amostragem) nos três métodos e na sugestão;
diálogo próprio (método, k, Terzaghi, "sugerir de novo"); os conjuntos novos
entram na árvore logo acima do original. Guardar as famílias no próprio
conjunto: descartado pelo usuário.

No 3.0.0a51: rascunho no arrasto (modo rápido) — mapas de tendência e campos
dos diedros eram ocultados e agora aparecem como contornos na esfera que
giram com a rede (`StereonetRenderer.draft`); eixos σ, nuvens do bootstrap,
polos da tendência e pontos graduados dos diedros se movem.

No 3.0.0a52: textos das figuras (rede, roseta, fábrica, 3D, paleotensão),
do relatório da aba Estatística e dos quatro plug-ins traduzíveis, com pt_BR
completo (catálogo de cada plug-in em `plugins/<nome>/locale/`). Letras cardeais
das figuras traduzidas (pt_BR: N, L, S, O; `CARDINAL_LABELS`). Ficam em inglês as
mensagens de erro do código científico (`core/`, `focal.py`, `analysis.py`…) e as
notas gravadas na origem dos conjuntos (importação MagIC, divisões).

No 3.0.0a54, pedidos do Ginaldo (`../things_todo.txt`): opção "Cardinal tick
marks (N, E, S, W)" na aba Projeção, independente das marcas de 10° (antes
"Azimuth ticks"); exemplo `qplot_rhr.txt` (planos de `qplot.txt` em strike
RHR/mergulho; a importação RHR já existia e é escolhida pelo cabeçalho
`strike`); diagrama de Woodcock sem as retas de C constante (com o limite
padrão 2, a única visível era a de C = 2, que ia de um máximo ao outro dos
eixos; o C de cada conjunto continua no relatório).

## Adiado por decisão do usuário

* **S6** (sentido indefinido quando a estria não tem componente na direção do
  código): tentado e revertido — quebra `test_fault_rotation_preserves_slip_vectors`,
  pois o sentido passaria a depender da orientação depois de girar o dataset.
  Se for feito, decidir na importação (orientação de campo), não em
  `slip_vectors`.
* **S8** (hemisfério superior: direções paleomag espelhadas em relação aos
  eixos) — o usuário vai conversar com o pessoal do paleomag.
* **S10, S11** (sismologia: plano auxiliar horizontal; constante do Mw no NDK)
  — o usuário vai conversar com o pessoal da sismologia.

## A fazer

P2: nenhum.

P3: figura escura no tema escuro; T-TECTO, TectonicsFP, vetores diferença, modelos
de estilo. Fora, por decisão do usuário: PLY → planos (ply2atti),
talvez no futuro, mas não no OpenStereo.

Suíte do Arthur: só foram adaptados os testes de contornos na esfera
(`tests/test_spherecontour.py`) e do plug-in do OS2 (`tests/test_os2_import.py`).
Os de núcleo/falhas/paleotensão/plug-ins cobrem a lista "Não quebrar" da
especificação e valeria adaptá-los (os que comparam com mplstereonet,
auttitude, PmagPy precisariam de valores de referência gravados).

Próximo passo: a definir com o usuário.
