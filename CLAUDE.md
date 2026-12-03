# OpenStereo 3 — instruções para o Claude

Refatoração do OpenStereo (2010, wxPython) para Python moderno: PySide6 +
matplotlib, interface tipo SIG, pacotes Linux e Windows que rodam sem
instalar nada.
Responder ao usuário em português; código, comentários e interface em inglês.

## Organização local

Os comandos abaixo rodam de dentro de `openstereo/` (o repositório).

```
openstereo_claude/
├── openstereo/      ← o repositório (remoto: github.com/spamlab-usp/openstereo, ramo main; contém este CLAUDE.md)
├── releases/        ← pacotes testados pelo usuário: Linux .tar.xz, Windows .zip (fora do git)
└── historico-zips/  ← zip do código de cada versão (openstereo-<versão>-src.zip)
```

O repositório foi criado a partir dos zips das versões anteriores; as tags
existem para v3.0.0a1 e de v3.0.0a13 em diante (a2–a12 não foram marcadas,
e está tudo bem assim).

## Versões

* A versão fica em dois lugares, sempre iguais: `src/openstereo/__init__.py`
  e `pyproject.toml` (formato 3.0.0aNN).
* O código no repositório já está na versão do **próximo** pacote. A entrega é
  um comando só, que o usuário roda na máquina dele:
  ```bash
  bash packaging/release.sh 3.0.0aNN "mensagem do commit" [--windows] [--macos] [--all]
  ```
  Ele: (1) acerta a versão nos dois arquivos se preciso; (2) roda a suíte
  inteira; (3) faz o commit das mudanças com a mensagem; (4) gera o pacote
  Linux (Windows com `--windows`, macOS arm64 e x86_64 com `--macos`, os três
  com `--all`); grava versão e data no `CITATION.cff`; (5) cria a tag `v3.0.0aNN`; (6) guarda
  o zip do código da tag em `../historico-zips/` e move os pacotes para
  `../releases/`; (7) sobe a versão para aNN+1 e faz commit. Para no primeiro
  erro e não sobrescreve nada (recusa tag, zip ou pacote já existentes).
  **Pacotes e entrega são sempre do usuário** (para poupar cota): o Claude
  não roda `release.sh` nem os `build_bundle.sh`; ao terminar uma mudança,
  sugere a mensagem de commit e o comando de release.
  Não incrementar a versão de novo antes do próximo pacote.
* Commits pequenos e descritivos. Remoto `origin` = github.com/spamlab-usp/openstereo
  (público, ramo `main`); push só quando o usuário pedir. Commits com o e-mail
  noreply do GitHub (já no `git config` local). Releases no GitHub: pre-release
  `vX` com os pacotes de `../releases/` anexados (`gh release create`), também só
  quando o usuário pedir.
* Ritmo combinado (2026-12-01): depois de cada entrega, quando o usuário pedir,
  `git push origin main --tags` (a CI roda); release no GitHub só para versões
  entregues com `--all` (os três sistemas), com notas de mudança que o Claude
  redige e o usuário revisa. Alphas intermediárias só de Linux ficam só como tag.
* Roteiro de PRs (merge com rebase) e releases no GitHub: `docs/GITHUB.md`.

## Comandos

```bash
python -m pytest                        # testes (a GUI roda offscreen sozinha)
python -m pytest tests/test_gui.py      # só a interface
bash packaging/linux/build_bundle.sh    # gera dist/OpenStereo-<versão>-linux-x86_64.tar.xz
bash packaging/windows/build_bundle.sh  # gera dist/OpenStereo-<versão>-windows-x86_64.zip
bash packaging/macos/build_bundle.sh arm64|x86_64  # gera dist/OpenStereo-<versão>-macos-<arq>.zip
bash packaging/release.sh <versão> "<mensagem>" [--windows] [--macos] [--all]   # entrega completa (ver Versões)
python -m sphinx -b html docs/devguide docs/devguide/_build/html   # manual do desenvolvedor (inglês; PDF: -M latexpdf ... docs/devguide/_build)
```

## Pacote Windows

Pasta portátil (sem instalador) com `OpenStereo.exe`, compilada no Linux
(build cruzado, sem Windows nem Wine):

* Python 3.12 do python-build-standalone para Windows + wheels `win_amd64`
  baixadas com `pip --platform win_amd64`, nas mesmas versões de
  `packaging/requirements-bundle.txt`;
* `prune_bundle.py` poda o que não é usado (Qt por fecho de dependências) e
  **falha** se alguma DLL importada não estiver na pasta nem for do Windows
  (lista `SYSTEM_DLLS`); copia o runtime MSVC para junto do `python.exe`;
* `.pyc` gerados com um Python 3.12 Linux de mesma versão;
* `OpenStereo.exe` = `launcher.c` (chama `python\pythonw.exe -I -m openstereo`,
  repassando argumentos e definindo `OPENSTEREO_PLUGIN_PATH`), compilado com
  `zig cc` (`pip install ziglang`), com ícone e versão de `openstereo.rc.in`;
  `openstereo-console.bat` abre com console para ver erros.

Requisitos do build: curl, objdump, rsvg-convert, zip, python3 com Pillow e
ziglang. Não dá para rodar o resultado aqui: o teste é o usuário no Windows.

## Pacote macOS

`OpenStereo.app` num .zip, um por arquitetura (arm64, x86_64), macOS 12+,
também compilado no Linux:

* Python 3.12 do python-build-standalone para macOS + wheels
  `macosx_12_0_<arq>` (mesmas versões de `requirements-bundle.txt`);
* `Contents/` é o prefixo do Python: o interpretador fica em
  `Contents/MacOS/python3.12` (carrega `@executable_path/../lib/libpython3.12.dylib`
  e acha `Contents/lib/python3.12` sozinho, com `-I`), então os subprocessos
  (bootstrap, reinício) funcionam e o macOS vê o processo como o app;
  `Contents/MacOS/OpenStereo` é o lançador (sh), plug-ins em
  `Contents/Resources/plugins`;
* `prune_bundle.py` lê Mach-O em Python (o binutils não lê), afina os
  arquivos universal2 para a arquitetura, poda o Qt por fecho de dependências
  e **falha** se alguma biblioteca referenciada não estiver no pacote nem for
  do sistema, se um binário pedir macOS > 12 ou (arm64) não tiver assinatura;
* sem Developer ID nem notarização: o usuário roda
  `xattr -dr com.apple.quarantine` na primeira vez (README do pacote).

Não dá para rodar o resultado aqui: o teste é num Mac.

## Testes

* Ambiente: conda env `openstereo` (Python 3.12, mesmas versões de
  `packaging/requirements-bundle.txt`, mais pytest). O Claude chama o Python
  dele direto: `~/miniconda3/envs/openstereo/bin/python -m pytest ...`.
  Recriar: `conda create -n openstereo python=3.12`, depois
  `pip install -r packaging/requirements-bundle.txt pytest`.
* O Claude roda só os testes do que mudou ou é novo
  (`python -m pytest tests/test_x.py -k ...`), não a suíte inteira.
  Testes de `test_gui.py` dependem do estado deixado pelos anteriores
  (fixture por módulo): se um falhar sozinho, rodar o arquivo inteiro.
* A suíte inteira roda no `release.sh`, na máquina do usuário; se quebrar,
  o usuário avisa e o Claude corrige. Ela não pode quebrar.

## Trabalho em andamento

Pendências dos testes externos do a36 (Arthur Endlein): `docs/PENDENCIAS_A36.md`
— o que foi feito, o que o usuário adiou (S6, S8, S10, S11) e o que falta.
Atualizar esse arquivo ao terminar cada item.

## Arquitetura (detalhes em docs/ARQUITETURA.md)

* `core/` — numérico, sem Qt. Datasets imutáveis (`core/datasets.py`); dado
  bruto nunca é alterado, toda transformação gera dataset novo.
* `project.py` — modelo do projeto; camadas com dataclasses de estilo cujos
  metadados geram o painel de propriedades. **Valores padrão de parâmetros
  ficam aqui**, nunca nas funções numéricas.
* `plotting/` — renderizadores matplotlib (sem Qt); `gui/` — PySide6.
* `report.py` — relatório HTML (aba Statistics).
* Desfazer/refazer (`gui/undo.py`): instantâneos do projeto gravados em
  `Controller.notify`; toda edição precisa terminar em `notify()` (ou
  `notify_structure()`) e não pode alterar um dataset no lugar.
* **Plug-ins** (guia: `docs/PLUGINS.md`): `registry.py` (registros, sem Qt) e
  `plugin_loader.py`. O programa-base é redes, roseta, fábrica, 3D,
  estatística, falhas e paleotensão; **sismologia, paleomag, análise
  cinemática de taludes e importação de projetos do OS2 são plug-ins** em
  `src/openstereo/plugins/seismology/`, `paleomag/`, `kinematics/` e
  `openstereo2_import/` (ciência, desenho, GUI e dados de exemplo dentro
  de cada um; a análise cinemática faz planar, cunha, tombamento flexural e
  direto numa camada `slope`, tudo ligado por padrão). O núcleo não importa
  nada dos plug-ins nem testa `kind` deles: o que for específico entra por um
  registro. Funcionalidade nova e opcional → de preferência um plug-in.
  Plug-ins são importados como `openstereo_plugins.<nome>`; os pacotes levam a
  pasta `plugins/` para junto do executável.

## Dados de exemplo

Os do programa-base existem em dois lugares com o mesmo conteúdo:

* `sample_data/` (raiz) — usado pelos testes e copiado para o pacote Linux;
* `src/openstereo/resources/sample_data/` — vai no pacote pip.

Arquivo novo ou alterado vai para os **dois**. Extensão nova precisa ser
incluída em `[tool.setuptools.package-data]` no `pyproject.toml`.

Os de um plug-in ficam só em `src/openstereo/plugins/<nome>/sample_data/`
(registrados com `api.sample_folder`; nos testes: `SEIS_DATA`, `PMAG_DATA`
de `tests/conftest.py`, que carrega os plug-ins antes dos testes).

## Dependências

* Só numpy, matplotlib e PySide6-Essentials (nada de SciPy/GDAL/openpyxl;
  ver `core/distributions.py`, `core/vector_io.py`, `core/xlsx.py`).
* As versões dos pacotes Linux e Windows ficam fixadas em `packaging/requirements-bundle.in`
  e `.txt`; mudar uma dependência no `pyproject.toml` implica conferir esses
  arquivos também.

## Plataformas

O CI (`.github/workflows/tests.yml`) roda em Linux, Windows e macOS, Python
3.10–3.13. Fora de `packaging/` (scripts de build, que rodam no Linux),
nada específico de Linux: usar `pathlib`, sem caminhos fixos nem comandos de
shell.

## Convenções científicas

* Eixos x = E, y = N, z = up; projeção no hemisfério inferior.
* Falhas: n = normal para cima (capa), s = deslizamento da capa.
  Tensão positiva.
* Paleomag: direções são vetores (I > 0 para baixo); para cima → mesma
  declinação, símbolo vazado. AMS: tensores no formato PmagPy/MagIC
  (x1 = N, x2 = E, x3 = baixo), convertidos para E, N, up.
* Bootstraps e simulações sempre com semente explícita.

## Como trabalhar

* Regras de código científico: falhar alto (sem `except` genérico nem valor
  padrão escondido), unidades e convenções explícitas, reprodutibilidade.
* Validar contra referências externas e registrar nos testes os valores de
  referência: SG2PS (paleotensão), GCMT/ISC, RFOC, FMC, PROJ (geodésia),
  PmagPy (paleomag/AMS).
* Listas de métodos na interface em ordem cronológica (paleotensão, diedros).
* Traduções (`i18n.py`, guia em `docs/TRANSLATING.md`): todo texto visível
  novo vai em `_()` com string literal (partes variáveis com `.format()`
  depois); textos de nível de módulo com `N_()` e `_()` onde aparecem; nunca
  usar `_` como variável. Rótulos de `opt()` (e `choices={...}` literais) são
  extraídos sozinhos. Depois de mudar textos, rodar
  `python tools/update_translations.py` (o teste de `test_i18n.py` falha se
  o `.pot`/`.po` estiver desatualizado) e traduzir as entradas novas em
  `locale/pt_BR.po`. Chaves salvas em projeto/configuração não se traduzem.
* Barras de ferramentas: só ícones (`gui/icons.py`: SVGs na cor do texto do
  tema; `IconToolbar.add_tool` com tooltip descritivo), em todos os painéis,
  inclusive os de plug-ins; ordem da rede em `StereonetPanel.TOOLS`.
