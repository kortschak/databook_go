//go:generate bash -c "rm -f CH02_SEC04_1_SpectrogramChirp*.png"
//go:generate gd -o CH02_SEC04_1_SpectrogramChirp.md CH02_SEC04_1_SpectrogramChirp.go

package main

import (
	"math"
	"math/cmplx"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/dsp/window"
	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette/moreland"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	dt := 0.001
	t := floats.Span(make([]float64, 2000), 0, 2-dt)
	f0 := 50.0
	f1 := 250.0
	t1 := 2.0
	x := make([]float64, len(t))
	for i, v := range t {
		x[i] = math.Cos(2 * math.Pi * v * (f0 + (f1-f0)*v*v/(3*t1*t1)))
	}

	times, freqs, power := spectrogram(x, 128, 120, 1/dt)

	p := plot.New()
	p.X.Label.Text = "Time (s)"
	p.Y.Label.Text = "Frequency (Hz)"
	colors := moreland.ExtendedBlackBody()
	h := plotter.NewHeatMap(grid{x: times, y: freqs, z: power}, nil)
	colors.SetMin(h.Min)
	colors.SetMax(h.Max)
	h.Palette = colors.Palette(256)
	h.Rasterized = true
	p.Add(h)

	bar := plot.New()
	bar.HideX()
	bar.X.Padding = 0
	bar.Y.Padding = 0
	bar.Y.Label.Text = "Power (dB/Hz)"
	bar.Add(&plotter.ColorBar{ColorMap: colors, Vertical: true})

	c := vgimg.New(18*vg.Centimeter, 12*vg.Centimeter)
	dc := draw.New(c)
	const barWidth = 3 * vg.Centimeter
	split := dc.Max.X - dc.Min.X - barWidth
	p.Draw(draw.Crop(dc, 0, -barWidth-vg.Millimeter, 0, 0))
	bar.Draw(draw.Crop(dc, split, 0, 0, 0))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// spectrogram returns the power spectral density of x in decibels for each
// segment of n samples, with successive segments sharing overlap samples. The
// sampling frequency is fs. Rows of power correspond to frequencies and columns
// to the times of the segment centers.
//
// Segments are Hann windowed and power is scaled as it is by Matplotlib's
// specgram.
func spectrogram(x []float64, n, overlap int, fs float64) (times, freqs []float64, power [][]float64) {
	win := make([]float64, n)
	floats.AddConst(1, win)
	window.Hann(win)
	scale := fs * floats.Dot(win, win)

	fft := fourier.NewFFT(n)
	freqs = make([]float64, n/2+1)
	power = make([][]float64, len(freqs))
	for i := range freqs {
		freqs[i] = fft.Freq(i) * fs
	}

	seg := make([]float64, n)
	coeffs := make([]complex128, len(freqs))
	for start := 0; start+n <= len(x); start += n - overlap {
		times = append(times, (float64(start)+float64(n)/2)/fs)
		floats.MulTo(seg, win, x[start:start+n])
		fft.Coefficients(coeffs, seg)
		for i, v := range coeffs {
			psd := real(v*cmplx.Conj(v)) / scale
			if i != 0 && 2*i != n {
				psd *= 2 // Include the power at the negative frequency.
			}
			power[i] = append(power[i], 10*math.Log10(psd))
		}
	}
	return times, freqs, power
}

type grid struct {
	x, y []float64
	z    [][]float64
}

func (g grid) Dims() (c, r int)   { return len(g.x), len(g.y) }
func (g grid) Z(c, r int) float64 { return g.z[r][c] }
func (g grid) X(c int) float64    { return g.x[c] }
func (g grid) Y(r int) float64    { return g.y[r] }
