class RelativeValue:
    @staticmethod
    def iv_rv_spread(iv_atm: float, rv_20d: float) -> float:
        """ Returns the spread (IV - RV). Positive = Vol Rich, Negative = Vol Cheap. """
        return iv_atm - rv_20d
```
