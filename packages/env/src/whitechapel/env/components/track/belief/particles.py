class Particles:
    """Imaginary Jacks.

    loc: (n,) current spot; visited: (n, S) spots visited tonight; hyp: (n,) hideout
    hypothesis steering the moves; ll: (n, S) log-likelihood of the path so far if
    the hideout were each spot; path: (n, moves+1) spots tonight, in order.
    """

    def __init__(self, loc, visited, hyp, ll, path):
        self.loc, self.visited, self.hyp, self.ll, self.path = loc, visited, hyp, ll, path

    def __len__(self):
        return len(self.loc)

    def take(self, idx) -> "Particles":
        return Particles(
            self.loc[idx],
            self.visited[idx],
            self.hyp[idx],
            self.ll[idx],
            self.path[idx],
        )
