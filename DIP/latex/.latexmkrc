# 中文报告必须用 XeLaTeX。下面全部写绝对路径，避免 Cursor 里 PATH 不含 texbin 导致 ENOENT。
$ENV{'PATH'} = '/Library/TeX/texbin:' . ($ENV{'PATH'} // '');

$xelatex = '/Library/TeX/texbin/xelatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$bibtex  = '/Library/TeX/texbin/bibtex %O %B';
$xdvipdfmx = '/Library/TeX/texbin/xdvipdfmx %O %S';

$pdf_mode = 5;
$bibtex_use = 2;
$clean_ext = 'synctex.gz xdv bbl';
