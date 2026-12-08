import os
import re
import glob
import xml.etree.ElementTree as ET

def sanear_xml_para_txt():
    print("=" * 80)
    print("🧹 SCRIPT 0: SANEAMENTO DE GABARITOS XML PARA TEXTO PLANO (.TXT)")
    print("=" * 80)

    pastas = [d for d in glob.glob("Med *") if os.path.isdir(d)]
    pastas.sort(key=lambda p: int(re.search(r'Med\s+(\d+)', os.path.basename(p), re.I).group(1)))

    convertidos = 0

    for pasta in pastas:
        nome_pasta = os.path.basename(pasta)
        med = re.sub(r'^Med\s+\d+\s+', '', nome_pasta, flags=re.I).strip().lower()

        caminho_xml = os.path.join(pasta, f"bula_{med}_anotada.xml")
        caminho_txt = os.path.join(pasta, f"bula_{med}.txt")

        if not os.path.exists(caminho_xml):
            print(f"⚠️ XML não encontrado em: {caminho_xml}")
            continue

        # Lê XML lidando com eventual codificação ISO-8859-1 ou UTF-8
        try:
            with open(caminho_xml, 'r', encoding='utf-8') as f:
                conteudo_xml = f.read()
        except UnicodeDecodeError:
            with open(caminho_xml, 'r', encoding='iso-8859-1') as f:
                conteudo_xml = f.read()

        # Extrai todo o texto interno descartando as tags <EM> e cabeçalhos XML
        root = ET.fromstring(conteudo_xml)
        texto_limpo = "".join(root.itertext()).strip()

        with open(caminho_txt, 'w', encoding='utf-8') as f_out:
            f_out.write(texto_limpo + "\n")

        convertidos += 1
        print(f"✅ [{nome_pasta}] Gerado: bula_{med}.txt ({len(texto_limpo.split())} palavras)")

    print(f"\n🎉 Concluído! {convertidos} arquivos .txt saneados em UTF-8.")

if __name__ == '__main__':
    sanear_xml_para_txt()