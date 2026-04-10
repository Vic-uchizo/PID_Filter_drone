from orangebox import Parser

parser = Parser.load("fichier test/btfl_all_2.bbl")
print(parser.field_names)