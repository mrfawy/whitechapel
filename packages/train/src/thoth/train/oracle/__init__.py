"""An agent measured against its game's oracles (core/oracle_registry.py):
how far it is from perfect play. For the person alone; the research agent
never runs it nor reads what it writes. One class per file.

oracle_settings.py    OracleSettings: the games a seat
seat_measurement.py   SeatMeasurement: one seat's games against the other seat's
                      oracle, next to perfect play's (that seat's oracle against it)
oracle_measure.py     measureSeats: every seat the agent plays measured
__main__.py           the oracle command, its measurements appended to
                      training/oracles/<game>/measurements.txt
"""
