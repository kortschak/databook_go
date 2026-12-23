//go:generate bash -c "rm -f CH03_SEC06_SparseRepresentation*.png"
//go:generate gd -o CH03_SEC06_SparseRepresentation.md CH03_SEC06_SparseRepresentation.go

package main

import (
	"bufio"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"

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
	path := filepath.FromSlash("../DATA/allFaces.mat")
	const miUINT8 = 2
	pixels, _, faces := readMAT(path, "faces", miUINT8)
	_, _, nFaces := readMAT(path, "nfaces", miUINT8)

	// Build training and test sets
	const (
		nTrain  = 30
		nTest   = 20
		nPeople = 20
	)
	train := mat.NewDense(pixels, nTrain*nPeople, nil)
	test := mat.NewDense(pixels, nTest*nPeople, nil)
	var base int
	for k := 0; k < nPeople; k++ {
		for i := 0; i < nTrain+nTest; i++ {
			img := faces[(base+i)*pixels : (base+i+1)*pixels]
			dst, col := train, k*nTrain+i
			if i >= nTrain {
				dst, col = test, k*nTest+i-nTrain
			}
			for j, v := range img {
				dst.Set(j, col, float64(v))
			}
		}
		base += int(nFaces[k])
	}

	// Downsample training images (build Theta) and normalize columns
	_, m := train.Dims()
	theta := mat.NewDense(smallRows*smallCols, m, nil)
	normTheta := make([]float64, m)
	for k := range normTheta {
		small := downsample(mat.Col(nil, k, train))
		normTheta[k] = floats.Norm(small, 2)
		floats.Scale(1/normTheta[k], small)
		theta.SetCol(k, small)
	}

	// Occlude test image (column 125 = test image 6, person 7)
	rnd := rand.New(rand.NewSource(1))
	x1 := mat.Col(nil, 125, test) // Clean image
	x2 := slices.Clone(x1)
	mustache := readGray(filepath.FromSlash("../DATA/mustache.jpg"))
	for i := range x2 {
		if mustache.At(i%faceRows, i/faceRows) != 255 {
			x2[i] = 0
		}
	}
	x3 := slices.Clone(x1)
	for _, i := range rnd.Perm(pixels)[:3*pixels/10] {
		x3[i] = math.Floor(255 * rnd.Float64()) // 30% occluded
	}
	x4 := slices.Clone(x1)
	for i := range x4 {
		x4[i] += 50 * rnd.NormFloat64() // Random noise
	}

	/*{md}
	Each image is represented by the combination of training images with the
	smallest L1 norm that is within a distance `eps` of the downsampled image. The
	residual when using only the training images of one person is then used to
	identify the person. The test images are of person 6, counting from zero.

	The Python code uses a general purpose optimizer for this and does not reach
	the minimum in every case. Its result for the mustache identifies the wrong
	person. Gonum does not provide a solver for this problem, so the alternating
	direction method of multipliers is used in the helper code below.
	*/

	for _, search := range []struct {
		name string
		x    []float64
		eps  float64
	}{
		{"clean", x1, 0.01},
		{"mustache", x2, 500},
		{"occlusion", x3, 1000},
		{"noise", x4, 10},
	} {
		s := sparseSolution(theta, downsample(search.x), search.eps)
		weights := floats.DivTo(make([]float64, m), s, normTheta)
		show.PNG(summary(search.name, s, train, weights, search.x, nTrain), "", "L1 search, "+search.name)
	}

	/*{md}
	Least squares does not give a sparse solution. All the training images are
	used, including those of other people.

	The Python code divides these weights by the norms of the columns of `Theta`
	although they were not found using the normalized columns, which makes all the
	residuals close to one. That is not done here, so the reconstruction is closer
	to the image than it is in the Python plots and the residuals do identify the
	person.
	*/

	var s4L2 mat.VecDense
	err := s4L2.SolveVec(train, mat.NewVecDense(pixels, x4))
	if err != nil {
		log.Fatal(err)
	}
	weights := s4L2.RawVector().Data
	show.PNG(summary("noise", weights, train, weights, x4, nTrain), "", "Least squares, noise")
}

/*{md}
The code below is helper code only.
*/

// readMAT returns the dimensions and column-major elements of the named matrix
// in the MATLAB 5 MAT-file at path. The elements are the little-endian bytes of
// the values, which must be stored as the given type.
func readMAT(path, name string, typ uint32) (rows, cols int, data []byte) {
	const (
		headerLen    = 128
		miMATRIX     = 14
		miCOMPRESSED = 15
	)

	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	r := bufio.NewReader(f)
	_, err = r.Discard(headerLen)
	if err != nil {
		log.Fatal(err)
	}

	for {
		var tag struct{ Type, Len uint32 }
		err := binary.Read(r, binary.LittleEndian, &tag)
		if err == io.EOF {
			log.Fatalf("no variable %s in %s", name, path)
		}
		if err != nil {
			log.Fatal(err)
		}
		variable := io.LimitReader(r, int64(tag.Len))
		elem := variable
		if tag.Type == miCOMPRESSED {
			elem, err = zlib.NewReader(variable)
			if err != nil {
				log.Fatal(err)
			}
			err = binary.Read(elem, binary.LittleEndian, &tag)
			if err != nil {
				log.Fatal(err)
			}
		}
		if tag.Type != miMATRIX {
			log.Fatalf("unexpected element type %d in %s", tag.Type, path)
		}

		readElement(elem) // Array flags.
		_, dims := readElement(elem)
		_, gotName := readElement(elem)
		if string(gotName) == name {
			gotType, data := readElement(elem)
			if gotType != typ || len(dims) != 8 {
				log.Fatalf("%s is not a matrix with element type %d", name, typ)
			}
			rows := int(binary.LittleEndian.Uint32(dims[:4]))
			cols := int(binary.LittleEndian.Uint32(dims[4:]))
			return rows, cols, data
		}

		_, err = io.Copy(io.Discard, variable)
		if err != nil {
			log.Fatal(err)
		}
	}
}

// readElement returns the type and data of the next MAT-file data element.
func readElement(r io.Reader) (typ uint32, data []byte) {
	var tag [8]byte
	_, err := io.ReadFull(r, tag[:])
	if err != nil {
		log.Fatal(err)
	}
	typ = binary.LittleEndian.Uint32(tag[:4])
	if n := typ >> 16; n != 0 {
		// Elements of up to four bytes are held in the tag.
		return typ & 0xffff, tag[4 : 4+n]
	}
	n := int(binary.LittleEndian.Uint32(tag[4:]))
	data = make([]byte, (n+7)/8*8) // Elements are padded to eight bytes.
	_, err = io.ReadFull(r, data)
	if err != nil {
		log.Fatal(err)
	}
	return typ, data[:n]
}

// downsample returns the pixels of the image in x, which are in column-major
// order, reduced to smallRows×smallCols. The image is smoothed with a Gaussian
// before it is sampled, as it is by scikit-image's resize.
func downsample(x []float64) []float64 {
	var tmp, dst mat.Dense
	tmp.Mul(resampler(smallCols, faceCols), mat.NewDense(faceCols, faceRows, x))
	dst.Mul(&tmp, resampler(smallRows, faceRows).T())
	return dst.RawMatrix().Data
}

// Dimensions of the downsampled images.
const (
	smallRows = 12
	smallCols = 10
)

// resampler returns the matrix that smooths a vector of length src and then
// reduces it to length dst by linear interpolation.
func resampler(dst, src int) *mat.Dense {
	factor := float64(src) / float64(dst)
	sigma := (factor - 1) / 2
	radius := int(4*sigma + 0.5)
	kernel := make([]float64, 2*radius+1)
	for i := range kernel {
		d := float64(i-radius) / sigma
		kernel[i] = math.Exp(-d * d / 2)
	}
	floats.Scale(1/floats.Sum(kernel), kernel)

	r := mat.NewDense(dst, src, nil)
	for i := 0; i < dst; i++ {
		center, frac := math.Modf((float64(i)+0.5)*factor - 0.5)
		for j, k := range kernel {
			// Reflect about the first and last elements.
			for side, w := range []float64{1 - frac, frac} {
				at := int(center) + side + j - radius
				if at < 0 {
					at = -at
				}
				if at >= src {
					at = 2*(src-1) - at
				}
				r.Set(i, at, r.At(i, at)+w*k)
			}
		}
	}
	return r
}

// readGray returns the gray scale values of the image at path.
func readGray(path string) *mat.Dense {
	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		log.Fatal(err)
	}
	rect := img.Bounds()
	a := mat.NewDense(rect.Dy(), rect.Dx(), nil)
	for i := 0; i < rect.Dy(); i++ {
		for j := 0; j < rect.Dx(); j++ {
			c := color.GrayModel.Convert(img.At(rect.Min.X+j, rect.Min.Y+i)).(color.Gray)
			a.Set(i, j, float64(c.Y))
		}
	}
	return a
}

// sparseSolution returns the s with the smallest L1 norm for which the L2 norm
// of theta*s - y is no more than eps.
//
// It uses the alternating direction method of multipliers. The L1 norm is
// applied to a copy of s and the constraint to a copy of theta*s, with the
// differences from the copies being driven to zero. See section 6 of Boyd et al.
// https://doi.org/10.1561/2200000016.
func sparseSolution(theta *mat.Dense, y []float64, eps float64) []float64 {
	const (
		tol     = 1e-6
		maxIter = 200000
	)
	scale := floats.Norm(y, 2)
	tau := scale / 1000 // Amount to shrink by at each step.

	// Use (I + theta'*theta)^-1 = I - theta'*(I + theta*theta')^-1*theta
	// since this needs only the factors of a much smaller matrix.
	rows, cols := theta.Dims()
	var gram mat.SymDense
	gram.SymOuterK(1, theta)
	for i := 0; i < rows; i++ {
		gram.SetSym(i, i, gram.At(i, i)+1)
	}
	var chol mat.Cholesky
	ok := chol.Factorize(&gram)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}

	var (
		s     = mat.NewVecDense(cols, nil) // Copy of the solution.
		sDual = mat.NewVecDense(cols, nil)
		z     = mat.NewVecDense(rows, nil) // Copy of theta*s.
		zDual = mat.NewVecDense(rows, nil)

		prevS = mat.NewVecDense(cols, nil)
		prevZ = mat.NewVecDense(rows, nil)

		x, thetaX, rhs, tmp mat.VecDense
	)
	for i := 0; i < maxIter; i++ {
		// Find the x that is closest to both copies.
		tmp.SubVec(z, zDual)
		rhs.MulVec(theta.T(), &tmp)
		rhs.AddVec(&rhs, s)
		rhs.SubVec(&rhs, sDual)
		tmp.MulVec(theta, &rhs)
		err := chol.SolveVecTo(&tmp, &tmp)
		if err != nil {
			log.Fatal(err)
		}
		x.MulVec(theta.T(), &tmp)
		x.SubVec(&rhs, &x)
		thetaX.MulVec(theta, &x)

		// Reduce the L1 norm of s.
		prevS.CopyVec(s)
		sDual.AddVec(sDual, &x)
		for j := 0; j < cols; j++ {
			s.SetVec(j, shrink(sDual.AtVec(j), tau))
		}
		sDual.SubVec(sDual, s)
		change := distance(s, prevS) + distance(s, &x)

		// Move z to within eps of y.
		prevZ.CopyVec(z)
		zDual.AddVec(zDual, &thetaX)
		within := math.Min(1, eps/floats.Distance(zDual.RawVector().Data, y, 2))
		for j, v := range y {
			z.SetVec(j, v+within*(zDual.AtVec(j)-v))
		}
		zDual.SubVec(zDual, z)
		change += distance(z, prevZ) + distance(z, &thetaX)

		if change < tol*scale {
			return s.RawVector().Data
		}
	}
	log.Fatalf("no solution found after %d iterations", maxIter)
	return nil
}

// shrink returns x moved towards zero by tau, stopping at zero.
func shrink(x, tau float64) float64 {
	if math.Abs(x) <= tau {
		return 0
	}
	return x - math.Copysign(tau, x)
}

func distance(a, b *mat.VecDense) float64 {
	return floats.Distance(a.RawVector().Data, b.RawVector().Data, 2)
}

// summary returns an image showing the solution s, the reconstruction of x that
// is the product of train and weights, its difference from x, and the relative
// size of that difference when using only the perPerson images of each person.
func summary(name string, s []float64, train *mat.Dense, weights, x []float64, perPerson int) image.Image {
	black := color.RGBA{A: 255}
	coeffs := plot.New()
	coeffs.Title.Text = "s (" + name + ")"
	coeffs.Add(line(indices(len(s)), s, black))

	var recon, diff mat.VecDense
	target := mat.NewVecDense(len(x), x)
	recon.MulVec(train, mat.NewVecDense(len(weights), weights))
	diff.SubVec(target, &recon)

	errs := make(plotter.Values, len(weights)/perPerson)
	for k := range errs {
		from, to := k*perPerson, (k+1)*perPerson
		var part mat.VecDense
		part.MulVec(train.Slice(0, len(x), from, to), mat.NewVecDense(perPerson, weights[from:to]))
		part.SubVec(target, &part)
		errs[k] = mat.Norm(&part, 2) / mat.Norm(target, 2)
	}
	bars, err := plotter.NewBarChart(errs, 10)
	if err != nil {
		log.Fatal(err)
	}
	bars.Color = color.RGBA{B: 255, A: 255}
	residuals := plot.New()
	residuals.Title.Text = fmt.Sprintf("Residual by person (least: %d)", floats.MinIdx(errs))
	residuals.X.Label.Text = "Person"
	residuals.Add(bars)
	residuals.Y.Min = 0

	img := vgimg.New(21*vg.Centimeter, 25*vg.Centimeter)
	drawTiles(draw.New(img), 2,
		coeffs, residuals,
		imagePlot("Reconstruction", face(recon.RawVector().Data)),
		imagePlot("Difference", face(diff.RawVector().Data)),
	)
	return img.Image()
}

// indices returns the integers from zero up to n as floating point values.
func indices(n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = float64(i)
	}
	return x
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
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

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}

// imagePlot returns a plot of a as a gray scale image covering its full range.
func imagePlot(title string, a mat.Matrix) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	p.HideAxes()
	r, c := a.Dims()
	p.Add(plotter.NewImage(grayImage(a, mat.Min(a), mat.Max(a)), 0, 0, float64(c), float64(r)))
	return p
}

// grayImage returns a rendered as an image with min shown as black and max as
// white. Values outside this range are clamped.
func grayImage(a mat.Matrix, min, max float64) image.Image {
	r, c := a.Dims()
	img := image.NewGray(image.Rect(0, 0, c, r))
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			v := 255 * (a.At(i, j) - min) / (max - min)
			img.SetGray(j, i, color.Gray{Y: uint8(math.Min(math.Max(0, v), 255))})
		}
	}
	return img
}

// face returns the image held in the column-major pixels in v.
func face(v []float64) mat.Matrix {
	return mat.NewDense(faceCols, faceRows, v).T()
}

// Dimensions of the images in allFaces.mat.
const (
	faceRows = 192
	faceCols = 168
)
