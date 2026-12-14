from sqlalchemy.orm import Session


class RecordSet:
    """One kind of the league's records, over the registry's one session: every
    write is one transaction (one commit), so a crash leaves the file consistent."""

    def __init__(self, session: Session):
        self.session = session

    def _commit(self) -> None:
        """Commit, or undo everything since the last commit and re-raise (e.g. a
        duplicate player name), so the session stays usable."""
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
