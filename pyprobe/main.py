import sys
import helper as unswbc

def main():
    ct, game = unswbc.init()
    first = True
    while unswbc.update(ct, game):
        if first:
            import importlib.util
            ct.output_log("PYVER", sys.version.replace("\n", " "), "magic", importlib.util.MAGIC_NUMBER.hex(),
                          "dontwrite", sys.dont_write_bytecode, "cache_tag", sys.implementation.cache_tag,
                          "file", __file__, "helper", unswbc.__file__, "cached", getattr(unswbc, "__cached__", None))
            first = False
        ct.make_move(unswbc.Direction.NORTH)
        unswbc.end_turn()

if __name__ == "__main__":
    main()
