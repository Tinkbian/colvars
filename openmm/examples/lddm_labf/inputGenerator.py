"""BFEE 3.2.1 extension for exporting an Amber LDDM project after fitting."""
from BFEE2.inputGenerator import inputGenerator as _BFEEGenerator

if __package__:
    from .prepare_bfee import prepare_bfee
else:
    from prepare_bfee import prepare_bfee


class inputGenerator(_BFEEGenerator):
    """Keep BFEE's preparation methods and add a post-fit OpenMM export."""

    def generateLDDMFiles(self, bfee_dir, output_dir, *, engine="openmm",
                          full_strength, template):
        """Export fitted CVs, both Amber systems and the OpenMM driver scripts."""
        return prepare_bfee(bfee_dir, output_dir, engine=engine, full_strength=full_strength,
                            template=template)
