//go:generate bash -c "rm -f CH08_SEC08_1_TransferFunction*.png"
//go:generate gd -o CH08_SEC08_1_TransferFunction.md CH08_SEC08_1_TransferFunction.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/cmplx"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	/*{md}
	Gonum does not provide transfer functions. They are functions of a complex number,
	so a Go function can be used to find the frequency response.
	*/

	G := func(s complex128) complex128 { return 1 / (s*s + s + 2) }
	mag, phase := bode(floats.LogSpan(make([]float64, 500), 0.01, 10), system{col: mplBlue, response: G})
	phase.Y.Tick.Marker = degreeTicks{}
	phase.Y.Min, phase.Y.Max = -180, 0
	img := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	drawAligned(draw.New(img), mag, phase)
	show.PNG(img.Image(), "", "")

	/*{md}
	The Python code converts the state-space form of the same system to a transfer
	function to find the impulse response. The conversion is not needed, since the
	response is Ce<sup>At</sup>B, and Gonum provides the matrix exponential.
	*/

	A := mat.NewDense(2, 2, []float64{0, 1, -2, -1})
	B := mat.NewVecDense(2, []float64{0, 1})
	C := mat.NewVecDense(2, []float64{1, 0})

	it := floats.Span(make([]float64, 500), 0, 14)
	ia := make([]float64, len(it))
	for i, t := range it {
		var at, exp mat.Dense
		at.Scale(t, A)
		exp.Exp(&at)
		ia[i] = mat.Inner(C, &exp, B)
	}

	p := plot.New()
	p.Title.Text = "Impulse Response"
	p.X.Label.Text = "Time"
	p.Y.Label.Text = "Amplitude"
	zero := line([]float64{it[0], it[len(it)-1]}, []float64{0, 0}, color.Black, 1)
	zero.LineStyle.Dashes = []vg.Length{1, 2}
	p.Add(zero, line(it, ia, mplBlue, 1))
	img = vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// bode returns plots of the magnitude and phase of each of the systems at the
// frequencies in hz. The phase is between -180 and 180 degrees and is not
// unwrapped.
func bode(hz []float64, systems ...system) (mag, phase *plot.Plot) {
	mag, phase = plot.New(), plot.New()
	mag.Y.Label.Text = "Magnitude (dB)"
	phase.Y.Label.Text = "Phase (deg)"
	phase.X.Label.Text = "Frequency (Hz)"
	phase.Legend.Top = true
	for _, p := range []*plot.Plot{mag, phase} {
		p.X.Scale = plot.LogScale{}
		p.X.Tick.Marker = plot.LogTicks{Prec: -1}
		p.Add(plotter.NewGrid())
	}
	db := make([]float64, len(hz))
	deg := make([]float64, len(hz))
	for _, sys := range systems {
		for i, f := range hz {
			h := sys.response(complex(0, 2*math.Pi*f))
			db[i] = 20 * math.Log10(cmplx.Abs(h))
			deg[i] = cmplx.Phase(h) * 180 / math.Pi
		}
		mag.Add(line(hz, db, sys.col, 1))
		l := line(hz, deg, sys.col, 1)
		phase.Add(l)
		if sys.name != "" {
			phase.Legend.Add(sys.name, l)
		}
	}
	return mag, phase
}

// system is a transfer function with the name and color used to plot it.
type system struct {
	name     string
	col      color.Color
	response func(s complex128) complex128
}

func line(x, y []float64, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
	return l
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}

// degreeTicks places ticks at multiples of 45 degrees.
type degreeTicks struct{}

func (degreeTicks) Ticks(min, max float64) []plot.Tick {
	const step = 45
	var ticks []plot.Tick
	for v := step * math.Ceil(min/step); v <= max; v += step {
		ticks = append(ticks, plot.Tick{Value: v, Label: fmt.Sprint(v)})
	}
	return ticks
}

// drawAligned draws the plots in p to dc in a column with their x-axes aligned.
func drawAligned(dc draw.Canvas, p ...*plot.Plot) {
	rows := make([][]*plot.Plot, len(p))
	for i, p := range p {
		rows[i] = []*plot.Plot{p}
	}
	tiles := draw.Tiles{Rows: len(p), Cols: 1, PadY: 5 * vg.Millimeter}
	for i, row := range plot.Align(rows, tiles, dc) {
		p[i].Draw(row[0])
	}
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}
