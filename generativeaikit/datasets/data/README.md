# Bundled data

## `shakespeare.txt`

Eight consecutive plays from Project Gutenberg's public-domain *The Complete
Works of William Shakespeare* (ebook #100), used by `generativeaikit.datasets.shakespeare`.

- Source: <https://www.gutenberg.org/ebooks/100>. Fetched once with curl on
  2026-11-27, while www.gutenberg.org was down for maintenance, from the
  official Project Gutenberg mirror at
  <https://aleph.pglaf.org/1/0/100/100-0.txt> (5,422,721 bytes, SHA-256
  `a023115c2d4e2ee12221bdd780fdf2ac5a864fe225948656f51f8be462c7fffb`).
- Cut points, as 1-based line numbers of that file after converting CRLF to LF:
  lines 80234–117510, from the title line `THE TRAGEDY OF JULIUS CAESAR` up to
  the line before `MUCH ADO ABOUT NOTHING`. That is the whole of *Julius
  Caesar*, *King Lear*, *Love's Labour's Lost*, *Macbeth*, *Measure for
  Measure*, *The Merchant of Venice*, *The Merry Wives of Windsor* and *A
  Midsummer Night's Dream*. The Gutenberg header, licence and footer lie
  outside these lines.
- Edits: CRLF line endings converted to LF, trailing whitespace stripped from
  each line, leading and trailing blank lines removed, one final newline.
  Spelling and punctuation (curly quotes, dashes, accents) are untouched.
- Result: 989,777 bytes of UTF-8, 978,537 characters, 37,273 lines, 84
  distinct characters; SHA-256
  `bfa9f1f9be7f5bc38362cabd072f9fef91f523058635a9515b2ef9f78801dacc`.

The fetch happened only while the scaffold was built. The package never
downloads anything at runtime.
