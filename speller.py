class Speller:
    """Ghép chữ: một nhãn được giữ ổn định đủ `hold` giây thì ghi vào dòng chữ."""

    def __init__(self, hold=0.5, repeat=1.2):
        self.hold = hold          # giữ bao lâu thì ghi (giây)
        self.repeat = repeat      # giữ tiếp bao lâu thì ghi lặp lại cùng chữ (để gõ LL, EE...)
        self.text = ""
        self._cur = None
        self._since = 0.0
        self._fired = False
        self._fired_at = 0.0

    def _add(self, label):
        self.text += label if len(label) == 1 else label + " "   # chữ cái thì dính liền, từ thì thêm dấu cách

    def update(self, label, t, ok=True):
        """label: nhãn hiện tại (None nếu không có). ok=False thì không ghi.
        Trả về True nếu vừa ghi thêm một chữ."""
        if label is None or not ok:
            self._cur = None
            return False
        if label != self._cur:
            self._cur, self._since, self._fired = label, t, False
            return False
        if not self._fired and t - self._since >= self.hold:
            self._add(label)
            self._fired, self._fired_at = True, t
            return True
        if self._fired and t - self._fired_at >= self.repeat:
            self._add(label)
            self._fired_at = t
            return True
        return False

    def add_direct(self, label):
        self._add(label)
        self._cur = None

    def space(self):
        self.text += " "

    def back(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""