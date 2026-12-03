# GitHub: pull requests e releases

Roteiro do mantenedor para o repositório
[spamlab-usp/openstereo](https://github.com/spamlab-usp/openstereo).
Para cada etapa há o caminho pelo site e o equivalente no terminal (`gh`).
O fluxo de versões e o `release.sh` estão descritos no `CLAUDE.md` (seção Versões).

## 1. Pull requests (contribuições de outras pessoas)

Um PR é uma proposta de commits feita a partir do fork de alguém, para
entrar no `main` daqui.

### Onde ficam

Aba **Pull requests** do repositório. Cada PR tem quatro abas:

* **Conversation** — descrição, comentários e, no fim, o botão de merge;
* **Commits** — os commits que o PR traz;
* **Checks** — a CI (testes em Linux, Windows e macOS);
* **Files changed** — o diff. O **+** ao lado de uma linha abre um
  comentário naquela linha.

### Revisar

Na aba *Files changed*, botão **Review changes**:

* *Comment* — só comentar;
* *Approve* — aprovar;
* *Request changes* — pedir mudanças. O autor corrige no ramo dele e o PR se
  atualiza sozinho.

Para testar na própria máquina antes do merge:

```bash
gh pr checkout N        # cria um ramo local com o PR
python -m pytest ...    # testa, abre o programa etc.
git switch main         # volta para o main
```

### Fazer o merge

No fim da aba *Conversation*, a setinha ao lado do botão verde dá três opções:

* **Rebase and merge** — a preferida aqui: os commits entram um a um e o
  histórico fica linear;
* **Squash and merge** — junta tudo num commit só; boa quando o PR tem muitos
  commits pequenos;
* **Create a merge commit** — evitar (o histórico fica bifurcado).

**Depois de qualquer merge**, o GitHub fica à frente da máquina local.
Antes de mexer no código:

```bash
git pull
```

### Fechar sem merge

Escrever um comentário explicando o motivo e clicar em **Close pull request**.

### Pelo terminal

```bash
gh pr list                    # PRs abertos
gh pr view N                  # descrição
gh pr diff N                  # diff
gh pr checks N                # CI
gh pr checkout N              # baixa o PR num ramo local
gh pr comment N -b "texto"    # comentar
gh pr merge N --rebase        # merge
gh pr close N -c "motivo"     # fechar com comentário
```

## 2. Entrega e release

1. Gerar os pacotes (cria a tag e move os pacotes para `../releases/`):
   ```bash
   bash packaging/release.sh 3.0.0aNN "mensagem" --all
   ```
2. Enviar código e tag (a CI roda):
   ```bash
   git push origin main --tags
   ```
   Alphas só de Linux param aqui: ficam só como tag.
3. Criar a release (só para entregas com `--all`).

   **Pelo site:** aba **Releases** → **Draft a new release**:
   * *Choose a tag*: a tag criada pelo `release.sh` (ex.: `v3.0.0a55`);
   * título: `OpenStereo 3.0.0aNN (alpha)`;
   * notas: copiar as da release anterior e trocar a seção de mudanças.
     **Generate release notes** lista os PRs, mas não os commits diretos no
     `main`;
   * arrastar os quatro arquivos de `../releases/` para a área de anexos;
   * marcar **Set as a pre-release**;
   * **Save draft** (revisar depois) ou **Publish release**.

   **Pelo terminal:**
   ```bash
   gh release create v3.0.0aNN ../releases/OpenStereo-3.0.0aNN-* \
       --prerelease --title "OpenStereo 3.0.0aNN (alpha)" --notes-file notas.md
   ```
   Com `--draft`, sai como rascunho.

4. Publicar um rascunho: em **Releases**, abrir o rascunho (marcado *Draft*),
   clicar no lápis (**Edit**) e, no fim da página, **Publish release**.
   Pelo terminal: `gh release edit v3.0.0aNN --draft=false`.

   Rascunhos só aparecem para quem mantém o repositório; o link público
   (`.../releases/tag/v3.0.0aNN`) só funciona depois de publicar.

## Observações

* Uma release publicada pode ser editada depois (texto, anexos) ou apagada.
* Notas de release em inglês, como o resto do repositório; contribuições de
  outras pessoas citadas com o número do PR e o nome do autor.
